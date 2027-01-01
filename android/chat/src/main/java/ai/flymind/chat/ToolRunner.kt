package ai.flymind.chat

import android.content.ActivityNotFoundException
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.net.Uri
import android.os.BatteryManager
import android.provider.AlarmClock
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Runs the calls a tool-trained brain writes (scripts/tool_chats.py) and gives back the result the brain reads.
 *
 *     open <app>    open <app> : <query>    alarm HH:MM    timer <n> min    torch on|off    time    battery
 * Results: ok | offline | missing | a value. The brain only names the app; this class decides everything about the
 * phone: which installed app the name means (any app with a launcher icon, closest label wins, so "xomato" finds
 * Zomato), whether that app needs the internet (a short list of apps that never do; otherwise whether the app asks
 * for the INTERNET permission) and whether there is a working connection right now.
 */
class ToolRunner(private val ctx: Context) {
    data class App(val label: String, val pkg: String)

    private val apps: List<App> by lazy {
        val pm = ctx.packageManager
        val main = Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_LAUNCHER)
        pm.queryIntentActivities(main, 0).map { App(it.loadLabel(pm).toString().lowercase(Locale.ROOT).trim(), it.activityInfo.packageName) }
            .filter { it.pkg != ctx.packageName }.distinctBy { it.pkg }
    }

    fun online(): Boolean {
        val cm = ctx.getSystemService(Context.CONNECTIVITY_SERVICE) as ConnectivityManager
        val caps = cm.getNetworkCapabilities(cm.activeNetwork ?: return false) ?: return false
        return caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET) && caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_VALIDATED)
    }

    /** The installed app [name] means, or null: same label, then a label that contains it or is contained, then the
     *  closest label within a quarter of the name's length in single-letter edits. */
    fun find(name: String): App? {
        val n = name.lowercase(Locale.ROOT).trim()
        if (n.isEmpty()) return null
        apps.firstOrNull { it.label == n }?.let { return it }
        apps.filter { it.label.contains(n) || (it.label.length >= 4 && n.contains(it.label)) }.minByOrNull { it.label.length }?.let { return it }
        val best = apps.minByOrNull { edits(it.label, n) } ?: return null
        return if (edits(best.label, n) <= maxOf(1, n.length / 4)) best else null
    }

    fun needsInternet(app: App): Boolean {
        if (OFFLINE.any { app.label == it || app.label.startsWith("$it ") || app.label.endsWith(" $it") }) return false
        return try {
            ctx.packageManager.getPackageInfo(app.pkg, PackageManager.GET_PERMISSIONS).requestedPermissions
                ?.contains("android.permission.INTERNET") == true
        } catch (e: PackageManager.NameNotFoundException) { true }
    }

    fun run(call: String): String = try {
        val c = call.trim()
        when {
            c == "time" -> SimpleDateFormat("HH:mm", Locale.ROOT).format(Date())
            c == "battery" -> (ctx.getSystemService(Context.BATTERY_SERVICE) as BatteryManager)
                .getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY).toString()
            c == "torch on" || c == "torch off" -> torch(c.endsWith("on"))
            c.startsWith("alarm ") -> {
                val (h, m) = c.removePrefix("alarm ").split(":").map { it.toInt() }
                start(Intent(AlarmClock.ACTION_SET_ALARM).putExtra(AlarmClock.EXTRA_HOUR, h).putExtra(AlarmClock.EXTRA_MINUTES, m)
                    .putExtra(AlarmClock.EXTRA_SKIP_UI, true))
            }
            c.startsWith("timer ") -> start(Intent(AlarmClock.ACTION_SET_TIMER)
                .putExtra(AlarmClock.EXTRA_LENGTH, c.removePrefix("timer ").removeSuffix(" min").trim().toInt() * 60)
                .putExtra(AlarmClock.EXTRA_SKIP_UI, true))
            c.startsWith("open ") -> {
                val parts = c.removePrefix("open ").split(" : ", limit = 2)
                val app = find(parts[0])
                if (app == null) "missing" else if (needsInternet(app) && !online()) "offline"
                else open(app, parts.getOrNull(1)?.trim().orEmpty())
            }
            else -> "missing"
        }
    } catch (e: Exception) { "missing" }

    private fun start(i: Intent): String = try {
        ctx.startActivity(i.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)); "ok"
    } catch (e: ActivityNotFoundException) { "missing" }

    /** Opens [app], at a search for [query] where the app is known to accept one; otherwise at its front page.
     *  Only the YouTube, Maps and Play Store forms are documented by their owners; the web-link forms rely on the app
     *  claiming its own site's links and fall back to the front page when it does not. */
    private fun open(app: App, query: String): String {
        if (query.isNotEmpty()) {
            val q = Uri.encode(query)
            val deep: Intent? = when {
                app.pkg == "com.google.android.youtube" -> Intent(Intent.ACTION_SEARCH).putExtra("query", query)
                app.pkg == "com.google.android.apps.maps" -> Intent(Intent.ACTION_VIEW, Uri.parse("google.navigation:q=$q"))
                app.pkg == "com.android.vending" -> Intent(Intent.ACTION_VIEW, Uri.parse("market://search?q=$q"))
                else -> SEARCH.entries.firstOrNull { app.label.contains(it.key) }
                    ?.let { Intent(Intent.ACTION_VIEW, Uri.parse(it.value.replace("{q}", q))) }
            }
            if (deep != null) {
                try {
                    ctx.startActivity(deep.setPackage(app.pkg).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
                    return "ok"
                } catch (e: Exception) { /* the app does not take this link: open its front page instead */ }
            }
        }
        val launch = ctx.packageManager.getLaunchIntentForPackage(app.pkg) ?: return "missing"
        return start(launch)
    }

    private fun torch(on: Boolean): String {
        val cm = ctx.getSystemService(Context.CAMERA_SERVICE) as CameraManager
        val id = cm.cameraIdList.firstOrNull { cm.getCameraCharacteristics(it).get(CameraCharacteristics.FLASH_INFO_AVAILABLE) == true }
            ?: return "missing"
        cm.setTorchMode(id, on)
        return "ok"
    }

    companion object {
        /** Apps that work with no connection, by launcher label (whatever permissions they ask for). */
        val OFFLINE = setOf("calculator", "camera", "clock", "calendar", "gallery", "photos", "settings", "contacts", "phone",
            "dialer", "notes", "files", "file manager", "my files", "recorder", "voice recorder", "sound recorder", "messages",
            "messaging", "compass", "stopwatch", "fm radio", "radio", "music", "torch", "flashlight")

        /** label contains key -> the app's own web search link ({q} = the query). */
        val SEARCH = mapOf(
            "zomato" to "https://www.zomato.com/search?q={q}", "swiggy" to "https://www.swiggy.com/search?query={q}",
            "amazon" to "https://www.amazon.in/s?k={q}", "flipkart" to "https://www.flipkart.com/search?q={q}",
            "spotify" to "https://open.spotify.com/search/{q}", "myntra" to "https://www.myntra.com/{q}",
            "blinkit" to "https://blinkit.com/s/?q={q}", "bigbasket" to "https://www.bigbasket.com/ps/?q={q}",
            "jiosaavn" to "https://www.jiosaavn.com/search/{q}", "meesho" to "https://www.meesho.com/search?q={q}",
            "youtube music" to "https://music.youtube.com/search?q={q}")

        private val CALL = Regex("^(time|battery|torch (on|off)|alarm [0-2][0-9]:[0-5][0-9]|timer [0-9]{1,3} min|open [a-z0-9][a-z0-9 .&'+-]{0,39}( : [a-z0-9][a-z0-9 .&'+-]{0,39})?)$")
        private val HEADS = listOf("time", "battery", "torch on", "torch off", "alarm ", "timer ", "open ")

        /** A finished, well-formed call. */
        fun complete(s: String) = CALL.matches(s) && !s.endsWith(" ")

        /** Can [s] still grow into a well-formed call? The brain's call is decoded under this rule, byte by byte. */
        fun prefix(s: String): Boolean {
            if (s.length > 90) return false
            if (HEADS.any { it.startsWith(s) }) return true
            return when {
                s.startsWith("alarm ") -> Regex("^alarm ([0-2]([0-9](:([0-5][0-9]?)?)?)?)?$").matches(s)
                s.startsWith("timer ") -> Regex("^timer ([0-9]{1,3}( (m(in?)?)?)?)?$").matches(s)
                s.startsWith("open ") -> Regex("^open [a-z0-9][a-z0-9 .&'+-]{0,39}( :( [a-z0-9 .&'+-]{0,40})?)?$").matches(s) && !s.contains("  ")
                else -> false
            }
        }

        fun edits(a: String, b: String): Int {
            var prev = IntArray(b.length + 1) { it }
            for (i in 1..a.length) {
                val cur = IntArray(b.length + 1)
                cur[0] = i
                for (j in 1..b.length) cur[j] = minOf(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + if (a[i - 1] == b[j - 1]) 0 else 1)
                prev = cur
            }
            return prev[b.length]
        }
    }
}
