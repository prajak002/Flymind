package ai.flymind.chat

import android.app.Activity
import android.content.Intent
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Bundle
import android.speech.RecognizerIntent
import android.speech.tts.TextToSpeech
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.view.inputmethod.EditorInfo
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import java.io.ByteArrayOutputStream
import java.util.Locale

/**
 * Offline chat with a fly-wired brain: type a message, the brain writes its reply byte by byte on this device.
 * The Mic button uses the PHONE's own speech recogniser (not a FlyBrain model: FlyBrain-ASR has not learned yet,
 * docs/DISTILL_SPEC.md) and a spoken message gets its reply read out by the phone's own voice. Whether recognition
 * works without a network depends on the phone's recogniser and its downloaded languages.
 */
class MainActivity : Activity() {
    private val brains = HashMap<String, ChatBrain>()
    private var current = "watch"
    private val turns = ArrayList<Pair<ByteArray, ByteArray>>()            // (person, brain's part with its first marker)
    private val tools by lazy { ToolRunner(applicationContext) }
    @Volatile private var busy = false
    private var micLang = 0                                                // index into MIC_LANGS; long-press Mic to change
    private var speakNext = false                                          // the message came by voice: read the reply out
    private var tts: TextToSpeech? = null
    private var ttsReady = false

    private lateinit var status: TextView
    private lateinit var list: LinearLayout
    private lateinit var scroll: ScrollView
    private lateinit var input: EditText
    private lateinit var send: Button
    private lateinit var mic: Button
    private lateinit var pick: Map<String, Button>

    private fun dp(v: Int) = TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v.toFloat(), resources.displayMetrics).toInt()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(12), dp(12), dp(12), dp(8))
            fitsSystemWindows = true
        }
        root.addView(TextView(this).apply { text = "FlyBrain Chat"; textSize = 20f; setTypeface(typeface, Typeface.BOLD) })
        status = TextView(this).apply { textSize = 12f; typeface = Typeface.MONOSPACE; text = "loading..." }
        root.addView(status)

        val bar = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        val names = assets.list("")!!.filter { it.endsWith(".pte") }.map { it.removeSuffix(".pte") }
            .sortedBy { if (it == "watch") 0 else 1 }
        pick = names.associateWith { n ->
            Button(this).apply { text = "$n brain"; isAllCaps = false; setOnClickListener { if (!busy) use(n) } }
        }
        pick.values.forEach { bar.addView(it, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)) }
        bar.addView(Button(this).apply {
            text = "New chat"; isAllCaps = false
            setOnClickListener { if (!busy) { turns.clear(); list.removeAllViews() } }
        }, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
        root.addView(bar)

        list = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        scroll = ScrollView(this).apply { addView(list); isFillViewport = false }
        root.addView(scroll, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f))

        val row = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL; gravity = Gravity.BOTTOM }
        input = EditText(this).apply {
            hint = "Hinglish, Hindi, English..."
            textSize = 16f
            maxLines = 3
            imeOptions = EditorInfo.IME_ACTION_SEND
            setOnEditorActionListener { _, id, _ -> if (id == EditorInfo.IME_ACTION_SEND) { onSend(); true } else false }
        }
        send = Button(this).apply { text = "Send"; isAllCaps = false; isEnabled = false; setOnClickListener { onSend() } }
        mic = Button(this).apply {
            isAllCaps = false
            setOnClickListener { listen() }
            setOnLongClickListener { micLang = (micLang + 1) % MIC_LANGS.size; micLabel(); true }
        }
        micLabel()
        row.addView(input, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
        row.addView(mic)
        row.addView(send)
        root.addView(row)
        setContentView(root)

        if (names.isEmpty()) status.text = "no brain in this build (android/assets/chat is empty)" else use(names[0])
    }

    /** Switch to brain [name]; loads it and runs its self-test the first time. One brain stays in memory. */
    private fun use(name: String) {
        busy = true
        send.isEnabled = false
        pick.forEach { (n, b) -> b.setTypeface(null, if (n == name) Typeface.BOLD else Typeface.NORMAL) }
        status.text = "loading $name brain and running its self-test..."
        Thread {
            val msg = try {
                brains[current]?.takeIf { current != name }?.close()
                val b = brains.getOrPut(name) { ChatBrain(applicationContext, name) }
                current = name
                b.prepare()
                describe(b)
            } catch (e: Throwable) {
                "error loading $name: ${e.message}"
            }
            busy = false
            runOnUiThread { status.text = msg; send.isEnabled = brains[name]?.selfTestPassed == true }
        }.start()
    }

    private fun describe(b: ChatBrain): String {
        val speed = if (b.lastMsPerByte.isNaN()) "" else "\nlast reply: %.0f ms per byte".format(b.lastMsPerByte)
        return "${b.name}: FlyFormer-S, %,d parameters, run ${b.run}\nself-test ${b.selfTest}".format(b.params) + speed
    }

    /** The conversation as the brain reads it: 0x01 person 0x02 brain ..., then the new message. The oldest
     *  turns are dropped until it and the reply fit [MEMORY] bytes: a pass over 512 bytes costs several times one
     *  over 256, and every byte of the reply is one pass. */
    private fun context(b: ChatBrain, msg: ByteArray, room: Int): ByteArray {
        var from = 0
        while (true) {
            val o = ByteArrayOutputStream()
            for ((p, r) in turns.subList(from, turns.size)) { o.write(1); o.write(p); o.write(r) }
            o.write(1); o.write(msg)
            if (o.size() + room <= minOf(MEMORY, b.maxLen) || from >= turns.size) return o.toByteArray()
            from++
        }
    }

    private fun micLabel() { mic.text = "Mic " + MIC_LANGS[micLang].second }

    /** Ask the phone's recogniser for one spoken message in the Mic language; the text is sent as if typed. */
    private fun listen() {
        if (busy || !send.isEnabled) return
        val i = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            putExtra(RecognizerIntent.EXTRA_LANGUAGE, MIC_LANGS[micLang].first)
            putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, true)
            putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 1)
            putExtra(RecognizerIntent.EXTRA_PROMPT, "Boliye / speak (${MIC_LANGS[micLang].second})")
        }
        try {
            startActivityForResult(i, REQ_SPEECH)
            if (tts == null) tts = TextToSpeech(applicationContext) { ttsReady = it == TextToSpeech.SUCCESS }
        } catch (e: Exception) {
            status.text = "this phone has no speech recogniser: ${e.message}"
        }
    }

    @Deprecated("the platform's one-shot recogniser dialog still reports here")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode != REQ_SPEECH || resultCode != RESULT_OK) return
        val heard = data?.getStringArrayListExtra(RecognizerIntent.EXTRA_RESULTS)?.firstOrNull()?.trim().orEmpty()
        if (heard.isEmpty() || busy) return
        input.setText(heard)
        speakNext = true
        onSend()
    }

    /** Read a reply out with the phone's voice (Hindi voice for Devanagari, Indian English otherwise). */
    private fun speak(text: String) {
        val t = tts ?: return
        if (!ttsReady || text.isBlank()) return
        val hindi = text.any { it in '\u0900'..'\u097F' }
        t.language = if (hindi) Locale("hi", "IN") else Locale("en", "IN")
        t.speak(text, TextToSpeech.QUEUE_FLUSH, null, "reply")
    }

    private fun onSend() {
        val b = brains[current] ?: return
        if (busy) { b.stop = true; return }                                // the button reads "Stop" while a reply is written
        val text = input.text.toString().trim().replace('\n', ' ')
        if (text.isEmpty()) return
        val msg = text.toByteArray(Charsets.UTF_8).let { if (it.size > 200) it.copyOf(200) else it }
        input.setText("")
        val aloud = speakNext
        speakNext = false
        bubble(ChatBrain.decode(msg), mine = true)
        val out = bubble("...", mine = false)
        busy = true
        send.text = "Stop"
        val room = 120
        val ctx = context(b, msg, room)
        Thread {
            var made = ByteArray(0)
            var said = byteArrayOf(2)                                      // the brain's part of this turn, as it will be re-read
            var note = ""
            try {
                // A tool-trained brain may first write a call; the phone runs it and the brain reads what happened.
                val call = if (b.wantsTool(ctx)) b.call(ctx + 4.toByte()) else null
                if (call != null) {
                    val result = tools.run(call)
                    note = "[$call -> $result]\n"
                    said = byteArrayOf(4) + call.toByteArray() + 5.toByte() + result.toByteArray() + 2.toByte()
                    runOnUiThread { out.text = note }
                }
                made = b.reply(ctx + said, maxBytes = room) { s -> runOnUiThread { out.text = note + s; scrollDown() } }
            } catch (e: Throwable) {
                runOnUiThread { out.text = "error: ${e.message}" }
            }
            turns.add(msg to said + made)
            busy = false
            runOnUiThread {
                if (made.isEmpty() && out.text == "...") out.text = "(no reply)"
                send.text = "Send"
                if (aloud) speak(ChatBrain.decode(made))
                status.text = describe(b)
                scrollDown()
            }
        }.start()
    }

    private fun bubble(text: String, mine: Boolean): TextView {
        val t = TextView(this).apply {
            this.text = text
            textSize = 16f
            setTextColor(Color.WHITE)
            setTextIsSelectable(true)
            setPadding(dp(12), dp(8), dp(12), dp(8))
            background = GradientDrawable().apply {
                cornerRadius = dp(14).toFloat()
                setColor(if (mine) Color.rgb(0x1F, 0x6F, 0xEB) else Color.rgb(0x3A, 0x3F, 0x47))
            }
        }
        val lp = LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
            gravity = if (mine) Gravity.END else Gravity.START
            topMargin = dp(6)
            if (mine) leftMargin = dp(48) else rightMargin = dp(48)
        }
        list.addView(t, lp)
        scrollDown()
        return t
    }

    private fun scrollDown() = scroll.post { scroll.fullScroll(View.FOCUS_DOWN) }

    companion object {
        const val MEMORY = 256
        const val REQ_SPEECH = 71
        /** Recogniser languages: Indian English writes Hinglish in Latin letters, Hindi writes Devanagari. */
        val MIC_LANGS = listOf("en-IN" to "en/Hinglish", "hi-IN" to "Hindi")
    }

    override fun onDestroy() {
        brains.values.forEach { it.stop = true }
        tts?.shutdown()
        super.onDestroy()
    }
}
