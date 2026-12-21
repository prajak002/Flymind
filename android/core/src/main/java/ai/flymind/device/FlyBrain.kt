package ai.flymind.device

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import org.pytorch.executorch.EValue
import org.pytorch.executorch.Tensor
import org.pytorch.executorch.training.SGD
import org.pytorch.executorch.training.TrainingModule
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sqrt

/**
 * One fly brain (byte-level FlyFormer, exported by scripts/device_export.py) that trains and generates on this device.
 *
 * The program has one method, forward(ids [1, T], targets [1, T]) -> (loss, logits [T, 256]); ExecuTorch also returns
 * every gradient. Training: run it, then an optimizer step. Generation: run it with dummy targets and no step, so
 * generation always uses the weights as they are now. Not thread-safe: callers hold [lock].
 */
class FlyBrain(private val ctx: Context, val name: String) {
    val lock = Any()
    val dir = File(ctx.filesDir, "brain").apply { mkdirs() }
    val manifest: JSONObject
    val seq: Int
    val vocab: Int
    val params: Long
    private val module: TrainingModule
    private val train: ByteArray
    private val valid: ByteArray
    private var named: Map<String, Tensor> = emptyMap()
    private var keys: List<String> = emptyList()
    private var adamw: AdamW? = null
    private var sgd: SGD? = null
    private val rng = java.util.Random(1)

    var step = 0L; private set
    var bytesSeen = 0L; private set
    var optimizerName = "none"; private set
    var selfTest = "not run"; private set
    var selfTestPassed = false; private set
    var lastValidBpb = Double.NaN; private set

    init {
        val stamp = File(dir, "assets.stamp")
        val version = ctx.packageManager.getPackageInfo(ctx.packageName, 0).lastUpdateTime.toString()
        val fresh = !stamp.exists() || stamp.readText() != version
        for (f in listOf("$name.pte", "$name.json", "train.bin", "valid.bin")) copyAsset(f, fresh)
        if (fresh) {
            File(dir, "ckpt_$name.bin").delete()          // a new program means new weights: old checkpoints do not fit
            stamp.writeText(version)
        }
        manifest = JSONObject(File(dir, "$name.json").readText())
        seq = manifest.getInt("seq")
        vocab = manifest.getInt("vocab")
        params = manifest.getLong("params")
        module = TrainingModule.load(File(dir, "$name.pte").absolutePath)
        train = File(dir, "train.bin").readBytes()
        valid = File(dir, "valid.bin").readBytes()
    }

    private fun copyAsset(f: String, force: Boolean) {
        val out = File(dir, f)
        if (out.exists() && !force) return
        val tmp = File(dir, "$f.tmp")
        ctx.assets.open(f).use { i -> tmp.outputStream().use { o -> i.copyTo(o, 1 shl 20) } }
        tmp.renameTo(out)
    }

    private fun forward(ids: LongArray, tgt: LongArray): Array<EValue> {
        val shape = longArrayOf(1, seq.toLong())
        return module.executeForwardBackward("forward", EValue.from(Tensor.fromBlob(ids, shape)),
                                             EValue.from(Tensor.fromBlob(tgt, shape)))
    }

    private fun loss(out: Array<EValue>) = out[0].toTensor().dataAsFloatArray[0].toDouble()

    /** Direct view of a tensor's memory, or null when the binding only hands out copies. */
    private fun view(t: Tensor): FloatBuffer? = try {
        when (val b = t.getRawDataBuffer()) {
            is FloatBuffer -> b
            is ByteBuffer -> b.order(ByteOrder.nativeOrder()).asFloatBuffer()
            else -> null
        }
    } catch (e: Throwable) { null }

    /**
     * 1. the manifest's batch must give the exported loss (proves this runtime computes what the box computed);
     * 2. can Kotlin write the weights? Scale logit_scale, the loss must change, restore it, the loss must come back.
     *    Yes: AdamW with gradient clipping in Kotlin (what the box sweep found best). No: ExecuTorch's SGD.
     * 3. restore a checkpoint if one exists.
     */
    fun prepare(): String = synchronized(lock) {
        val st = manifest.getJSONObject("selftest")
        val ids = longs(st.getJSONArray("ids"))
        val tgt = longs(st.getJSONArray("targets"))
        val l0 = loss(forward(ids, tgt))
        val want = st.getDouble("loss")
        selfTestPassed = abs(l0 - want) < 1e-3
        selfTest = "${if (selfTestPassed) "PASS" else "FAIL"} (loss %.5f, exported %.5f)".format(l0, want)
        named = module.namedParameters("forward")
        keys = named.keys.sorted()
        val scaleKey = keys.firstOrNull { it.endsWith("logit_scale") }
        val buf = scaleKey?.let { view(named.getValue(it)) }
        var writable = false
        if (buf != null) {
            val old = buf.get(0)
            buf.put(0, old * 20f)
            val l1 = loss(forward(ids, tgt))
            buf.put(0, old)
            val l2 = loss(forward(ids, tgt))
            writable = abs(l1 - l0) > 1e-2 && abs(l2 - l0) < 1e-5
        }
        if (writable) {
            adamw = AdamW(keys.map { view(named.getValue(it))!! })
            optimizerName = "AdamW lr 3e-3, clip 1 (Kotlin)"
        } else {
            sgd = SGD.create(named, 0.03, 0.9, 0.0, 0.0, false)
            optimizerName = "SGD lr 0.03, momentum 0.9 (ExecuTorch; weights not writable from Kotlin)"
        }
        if (writable) loadCheckpoint()
        selfTest
    }

    /** One training step on a random window of train.bin. Returns the loss in bits per byte. */
    fun trainStep(): Double = synchronized(lock) {
        val i = rng.nextInt(train.size - seq - 1)
        val ids = LongArray(seq) { (train[i + it].toInt() and 0xff).toLong() }
        val tgt = LongArray(seq) { (train[i + it + 1].toInt() and 0xff).toLong() }
        val out = forward(ids, tgt)
        val grads = module.namedGradients("forward")
        val a = adamw
        if (a != null) {
            val warm = min(1.0, (step + 1) / 100.0)                        // 100-step warm-up, then constant
            a.step(keys.map { k -> grads.getValue(k).let { g -> view(g) ?: FloatBuffer.wrap(g.dataAsFloatArray) } },
                   (3e-3 * warm).toFloat(), clip = 1f, wd = 0.01f)
        } else {
            sgd!!.step(grads)
        }
        step++
        bytesSeen += seq
        loss(out) / ln(2.0)
    }

    /** Held-out bits per byte on [windows] evenly spaced windows of valid.bin. */
    fun evaluate(windows: Int = 16): Double = synchronized(lock) {
        var tot = 0.0
        val stride = (valid.size - seq - 1) / windows
        for (w in 0 until windows) {
            val i = w * stride
            val ids = LongArray(seq) { (valid[i + it].toInt() and 0xff).toLong() }
            val tgt = LongArray(seq) { (valid[i + it + 1].toInt() and 0xff).toLong() }
            tot += loss(forward(ids, tgt))
        }
        lastValidBpb = tot / windows / ln(2.0)
        lastValidBpb
    }

    /** Continue [prompt] by [n] bytes (temperature sampling over the top 40 bytes); [onByte] sees the text so far. */
    fun generate(prompt: String, n: Int = 120, temperature: Double = 0.8, onByte: (String) -> Unit = {}): String {
        val ctxBytes = ArrayList<Int>(prompt.toByteArray(Charsets.UTF_8).map { it.toInt() and 0xff })
        val gen = java.util.Random()
        val made = ArrayList<Byte>()
        repeat(n) {
            val window = ctxBytes.takeLast(seq)
            val ids = LongArray(seq) { if (it < window.size) window[it].toLong() else 0L }
            val logits = synchronized(lock) { forward(ids, LongArray(seq)) }[1].toTensor().dataAsFloatArray
            val row = (window.size - 1) * vocab
            val top = (0 until vocab).sortedByDescending { logits[row + it] }.take(40)
            val mx = logits[row + top[0]]
            val w = top.map { exp((logits[row + it] - mx) / temperature) }
            var r = gen.nextDouble() * w.sum()
            var pick = top.last()
            for ((j, b) in top.withIndex()) { r -= w[j]; if (r <= 0) { pick = b; break } }
            ctxBytes.add(pick)
            made.add(pick.toByte())
            onByte(String(made.toByteArray(), Charsets.UTF_8))
        }
        return String(made.toByteArray(), Charsets.UTF_8)
    }

    fun saveCheckpoint() = synchronized(lock) {
        val a = adamw ?: return@synchronized
        val tmp = File(dir, "ckpt_$name.bin.tmp")
        DataOutputStream(tmp.outputStream().buffered(1 shl 20)).use { o ->
            o.writeLong(params); o.writeLong(step); o.writeLong(bytesSeen); o.writeInt(keys.size)
            for ((j, k) in keys.withIndex()) {
                val p = view(named.getValue(k))!!
                o.writeUTF(k); o.writeInt(p.capacity())
                for (x in 0 until p.capacity()) o.writeFloat(p.get(x))
                for (x in a.m[j]) o.writeFloat(x)
                for (x in a.v[j]) o.writeFloat(x)
            }
            o.writeInt(a.t)
        }
        tmp.renameTo(File(dir, "ckpt_$name.bin"))
    }

    private fun loadCheckpoint() {
        val f = File(dir, "ckpt_$name.bin")
        val a = adamw ?: return
        if (!f.exists()) return
        try {
            DataInputStream(f.inputStream().buffered(1 shl 20)).use { i ->
                if (i.readLong() != params) return
                val s = i.readLong(); val b = i.readLong(); val n = i.readInt()
                if (n != keys.size) return
                for (j in 0 until n) {
                    val k = i.readUTF(); val c = i.readInt()
                    val p = view(named.getValue(k))!!
                    check(k == keys[j] && c == p.capacity())
                    for (x in 0 until c) p.put(x, i.readFloat())
                    for (x in 0 until c) a.m[j][x] = i.readFloat()
                    for (x in 0 until c) a.v[j][x] = i.readFloat()
                }
                a.t = i.readInt()
                step = s; bytesSeen = b
            }
        } catch (e: Throwable) {
            f.delete()
        }
    }

    private fun longs(a: JSONArray) = LongArray(a.length()) { a.getLong(it) }
}

/** AdamW (PyTorch defaults: betas 0.9 / 0.999, eps 1e-8, decoupled weight decay) with global-norm clipping. */
class AdamW(private val p: List<FloatBuffer>) {
    val m = p.map { FloatArray(it.capacity()) }
    val v = p.map { FloatArray(it.capacity()) }
    var t = 0

    fun step(g: List<FloatBuffer>, lr: Float, clip: Float, wd: Float, b1: Float = 0.9f, b2: Float = 0.999f, eps: Float = 1e-8f) {
        var sq = 0.0
        for (x in g) for (i in 0 until x.capacity()) { val y = x.get(i); sq += y * y }
        val norm = sqrt(sq).toFloat()
        val scale = if (clip > 0 && norm > clip) clip / norm else 1f
        t++
        val bc1 = 1f - b1.toDouble().pow(t).toFloat()
        val bc2 = 1f - b2.toDouble().pow(t).toFloat()
        for (j in p.indices) {
            val pj = p[j]; val gj = g[j]; val mj = m[j]; val vj = v[j]
            for (i in 0 until pj.capacity()) {
                val gi = gj.get(i) * scale
                mj[i] = b1 * mj[i] + (1 - b1) * gi
                vj[i] = b2 * vj[i] + (1 - b2) * gi * gi
                val w = pj.get(i) * (1 - lr * wd)
                pj.put(i, w - lr * (mj[i] / bc1) / (sqrt(vj[i] / bc2) + eps))
            }
        }
    }
}
