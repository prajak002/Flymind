package ai.flymind.device

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Build
import android.os.Debug
import android.os.PowerManager
import java.io.File

/** What the device is doing while it trains: heat, battery, memory. */
data class DeviceStats(val batteryTempC: Double, val batteryPct: Int, val charging: Boolean, val thermal: Int,
                       val nativeHeapMb: Double, val javaHeapMb: Double) {
    companion object {
        fun read(ctx: Context): DeviceStats {
            val b = ctx.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
            val temp = (b?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0) ?: 0) / 10.0
            val level = b?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
            val scale = b?.getIntExtra(BatteryManager.EXTRA_SCALE, 100) ?: 100
            val plugged = (b?.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0) ?: 0) != 0
            val pm = ctx.getSystemService(Context.POWER_SERVICE) as PowerManager
            val thermal = if (Build.VERSION.SDK_INT >= 29) pm.currentThermalStatus else -1
            val rt = Runtime.getRuntime()
            return DeviceStats(temp, if (scale > 0) level * 100 / scale else -1, plugged, thermal,
                               Debug.getNativeHeapAllocatedSize() / 1048576.0,
                               (rt.totalMemory() - rt.freeMemory()) / 1048576.0)
        }
    }
}

/** Shared state between the training service and the screen. */
object BrainState {
    @Volatile var brain: FlyBrain? = null
    @Volatile var status = "not loaded"
    @Volatile var running = false
    @Volatile var trainBpb = Double.NaN          // mean over the last 20 steps
    @Volatile var bytesPerSec = 0.0
    @Volatile var stats: DeviceStats? = null
    @Volatile var error: String? = null

    /** Loads the brain once (copies the assets, runs the self-test). Call off the main thread. */
    fun load(ctx: Context, name: String): FlyBrain = synchronized(this) {
        brain?.let { return it }
        status = "loading $name..."
        val b = FlyBrain(ctx.applicationContext, name)
        status = "self-test..."
        b.prepare()
        brain = b
        status = "ready"
        b
    }

    fun summary(): String {
        val b = brain ?: return status + (error?.let { "\n$it" } ?: "")
        val s = stats
        val lines = mutableListOf(
            "${b.name}: FlyFormer, %,d params".format(b.params),
            "self-test ${b.selfTest}",
            b.optimizerName,
            "step %,d · %s seen".format(b.step, bytes(b.bytesSeen)),
            "train %.3f · valid %.3f bits/byte".format(trainBpb, b.lastValidBpb),
            "%.0f bytes/s · %s".format(bytesPerSec, if (running) "training" else status))
        if (s != null) lines += "%.1f°C · %d%%%s · thermal %d · heap %.0f+%.0f MB".format(
            s.batteryTempC, s.batteryPct, if (s.charging) " charging" else "", s.thermal, s.nativeHeapMb, s.javaHeapMb)
        error?.let { lines += it }
        return lines.joinToString("\n")
    }

    private fun bytes(n: Long) = if (n < 1 shl 20) "%.0f kB".format(n / 1024.0) else "%.1f MB".format(n / 1048576.0)
}

/** CSV log of the run in the app's files (adb pull /sdcard/Android/data/<app>/files/brain/log_<name>.csv). */
class RunLog(ctx: Context, name: String) {
    val file = File(ctx.getExternalFilesDir(null) ?: ctx.filesDir, "brain/log_$name.csv").apply {
        parentFile?.mkdirs()
        if (!exists()) writeText("unix_ms,step,bytes,train_bpb,valid_bpb,bytes_per_s,battery_c,battery_pct,charging,thermal,native_mb,java_mb\n")
    }

    fun row(b: FlyBrain, train: Double, valid: Double, bps: Double, s: DeviceStats) {
        file.appendText("%d,%d,%d,%.4f,%s,%.1f,%.1f,%d,%d,%d,%.1f,%.1f\n".format(
            System.currentTimeMillis(), b.step, b.bytesSeen, train, if (valid.isNaN()) "" else "%.4f".format(valid),
            bps, s.batteryTempC, s.batteryPct, if (s.charging) 1 else 0, s.thermal, s.nativeHeapMb, s.javaHeapMb))
    }
}
