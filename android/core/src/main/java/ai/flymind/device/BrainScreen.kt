package ai.flymind.device

import android.Manifest
import android.app.Activity
import android.graphics.Typeface
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.util.TypedValue
import android.view.Gravity
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView

/** The whole app screen, built in code so the phone and the watch share it. [compact] = watch. */
object BrainScreen {
    private val prompts = listOf("The brain ", "Once upon a time", "In the summer of ", "Scientists found that ")

    fun show(act: Activity, model: String, compact: Boolean) {
        if (Build.VERSION.SDK_INT >= 33) act.requestPermissions(arrayOf(Manifest.permission.POST_NOTIFICATIONS), 1)
        val dp = { v: Int -> TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v.toFloat(), act.resources.displayMetrics).toInt() }
        val pad = if (compact) dp(26) else dp(16)
        val small = if (compact) 11f else 13f
        val col = LinearLayout(act).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(pad, pad, pad, pad * 2)
            gravity = if (compact) Gravity.CENTER_HORIZONTAL else Gravity.START
        }
        val title = TextView(act).apply { text = "FlyBrain"; textSize = if (compact) 16f else 22f; setTypeface(typeface, Typeface.BOLD) }
        val status = TextView(act).apply { textSize = small; typeface = Typeface.MONOSPACE; text = "loading..." }
        val train = Button(act).apply { text = "Start learning" }
        val prompt = EditText(act).apply { setText(prompts[0]); textSize = small; visibility = if (compact) android.view.View.GONE else android.view.View.VISIBLE }
        val talk = Button(act).apply { text = if (compact) "Speak" else "Generate" }
        val out = TextView(act).apply { textSize = small; typeface = Typeface.SERIF }
        listOf(title, status, train, prompt, talk, out).forEach { col.addView(it) }
        act.setContentView(ScrollView(act).apply { addView(col) })

        Thread { try { BrainState.load(act, model) } catch (e: Throwable) { BrainState.error = "error: ${e.message}" } }.start()

        train.setOnClickListener {
            if (BrainState.running) TrainService.stop(act) else TrainService.start(act, model)
        }
        var turn = 0
        talk.setOnClickListener {
            val b = BrainState.brain ?: return@setOnClickListener
            val p = if (compact) prompts[turn++ % prompts.size] else prompt.text.toString()
            talk.isEnabled = false
            out.text = p
            Thread {
                try {
                    b.generate(p, if (compact) 60 else 160) { s -> act.runOnUiThread { out.text = p + s } }
                } catch (e: Throwable) {
                    act.runOnUiThread { out.text = "error: ${e.message}" }
                }
                act.runOnUiThread { talk.isEnabled = true }
            }.start()
        }
        val h = Handler(Looper.getMainLooper())
        h.post(object : Runnable {
            override fun run() {
                if (act.isDestroyed) return
                if (!BrainState.running && BrainState.brain != null) BrainState.stats = DeviceStats.read(act)
                status.text = BrainState.summary()
                train.text = if (BrainState.running) "Stop learning" else "Start learning"
                h.postDelayed(this, 1000)
            }
        })
    }
}
