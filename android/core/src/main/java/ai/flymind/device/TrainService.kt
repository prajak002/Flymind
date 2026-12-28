package ai.flymind.device

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat

/**
 * Trains the brain in the foreground (it keeps going with the screen off) until stopped.
 * Every 20 steps: a CSV row; every 200: held-out bits/byte; every 500 and on stop: a checkpoint.
 * Pauses itself when the device reports severe heat (thermal status >= 3) and resumes when it cools.
 */
class TrainService : Service() {
    companion object {
        const val EXTRA_MODEL = "model"
        private const val CHANNEL = "flybrain"
        fun start(ctx: Context, model: String) {
            val i = Intent(ctx, TrainService::class.java).putExtra(EXTRA_MODEL, model)
            if (Build.VERSION.SDK_INT >= 26) ctx.startForegroundService(i) else ctx.startService(i)
        }
        fun stop(ctx: Context) {
            BrainState.running = false
            ctx.stopService(Intent(ctx, TrainService::class.java))
        }
    }

    private var worker: Thread? = null
    private var wake: PowerManager.WakeLock? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val model = intent?.getStringExtra(EXTRA_MODEL) ?: "watch"
        val nm = getSystemService(NotificationManager::class.java)
        if (Build.VERSION.SDK_INT >= 26) nm.createNotificationChannel(
            NotificationChannel(CHANNEL, "Fly brain training", NotificationManager.IMPORTANCE_LOW))
        ServiceCompat.startForeground(this, 1, note("starting"),
            if (Build.VERSION.SDK_INT >= 34) ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE else 0)
        if (worker?.isAlive == true) return START_STICKY
        wake = (getSystemService(Context.POWER_SERVICE) as PowerManager)
            .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "flybrain:train").apply { acquire() }
        BrainState.running = true
        worker = Thread({ loop(model) }, "flybrain-train").apply { start() }
        return START_STICKY
    }

    private fun loop(model: String) {
        try {
            val b = BrainState.load(this, model)
            val log = RunLog(this, model)
            if (b.lastValidBpb.isNaN()) b.evaluate()
            var window = 0.0; var n = 0; var t0 = System.nanoTime()
            while (BrainState.running) {
                val s0 = DeviceStats.read(this)
                if (s0.thermal >= 3) {                          // SEVERE: let it cool
                    BrainState.status = "paused: device hot (thermal ${s0.thermal})"
                    BrainState.stats = s0
                    Thread.sleep(30_000)
                    continue
                }
                window += b.trainStep(); n++
                if (n == 20) {
                    val dt = (System.nanoTime() - t0) / 1e9
                    BrainState.trainBpb = window / n
                    BrainState.bytesPerSec = n * b.seq / dt
                    val valid = if (b.step % 200 == 0L) b.evaluate() else Double.NaN
                    val s = DeviceStats.read(this)
                    BrainState.stats = s
                    log.row(b, BrainState.trainBpb, valid, BrainState.bytesPerSec, s)
                    if (b.step % 500 == 0L) b.saveCheckpoint()
                    getSystemService(NotificationManager::class.java).notify(1,
                        note("step %,d · %.2f bits/byte · %.0f B/s".format(b.step, BrainState.trainBpb, BrainState.bytesPerSec)))
                    window = 0.0; n = 0; t0 = System.nanoTime()
                }
            }
            b.saveCheckpoint()
            BrainState.status = "stopped"
        } catch (e: Throwable) {
            BrainState.error = "error: ${e.javaClass.simpleName}: ${e.message}"
            BrainState.running = false
        } finally {
            wake?.let { if (it.isHeld) it.release() }
            stopSelf()
        }
    }

    override fun onDestroy() {
        BrainState.running = false
        super.onDestroy()
    }

    private fun note(text: String): Notification = NotificationCompat.Builder(this, CHANNEL)
        .setContentTitle("Fly brain is learning")
        .setContentText(text)
        .setSmallIcon(android.R.drawable.ic_popup_sync)
        .setOngoing(true)
        .build()
}
