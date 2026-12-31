package net.mp3lab.bench

import android.app.Activity
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Intent
import android.graphics.Typeface
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.OpenableColumns
import android.view.WindowManager
import android.widget.*
import java.io.File
import java.util.Locale
import kotlin.concurrent.thread
import kotlin.math.exp
import kotlin.math.ln

class MainActivity : Activity() {
    private lateinit var log: TextView
    private lateinit var pick: Button

    /** One program of jniLibs; `args` go before the number of repetitions. */
    private class Program(val name: String, val lib: String, val args: (String) -> List<String>)

    override fun onCreate(saved: Bundle?) {
        super.onCreate(saved)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        val root = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(24, 24, 24, 24) }
        pick = Button(this).apply {
            text = "Choose MP3 files"
            setOnClickListener {
                startActivityForResult(
                    Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("audio/*")
                        .putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true), 1)
            }
        }
        val copy = Button(this).apply {
            text = "Copy the results"
            setOnClickListener {
                getSystemService(ClipboardManager::class.java).setPrimaryClip(ClipData.newPlainText("MP3 bench", log.text))
            }
        }
        log = TextView(this).apply { typeface = Typeface.MONOSPACE; textSize = 12f; setTextIsSelectable(true) }
        root.addView(pick)
        root.addView(copy)
        root.addView(log)
        setContentView(ScrollView(this).apply { addView(root); fitsSystemWindows = true })
    }

    override fun onActivityResult(request: Int, result: Int, data: Intent?) {
        if (result != RESULT_OK || data == null) return
        val clip = data.clipData
        val uris = if (clip != null) (0 until clip.itemCount).map { clip.getItemAt(it).uri } else listOfNotNull(data.data)
        if (uris.isEmpty()) return
        log.text = ""
        pick.isEnabled = false
        thread {
            say("${Build.MANUFACTURER} ${Build.MODEL} (${Build.HARDWARE}), Android ${Build.VERSION.RELEASE}, app ${packageManager.getPackageInfo(packageName, 0).versionName}")
            // log of the speeds relative to stock, by cores then program, for the summary
            val gains = LinkedHashMap<String, HashMap<String, MutableList<Double>>>()
            for ((i, uri) in uris.withIndex()) {
                val input = File(cacheDir, "in.mp3")
                try {
                    input.outputStream().use { o -> contentResolver.openInputStream(uri)!!.use { it.copyTo(o) } }
                    say("\n[${i + 1}/${uris.size}] ${nameOf(uri)}")
                    bench(input.absolutePath, gains)
                } catch (e: Exception) {
                    say("ERROR: ${e.message}")
                }
                input.delete()
            }
            if (uris.size > 1) {
                say("\nAll files, speed relative to stock (geometric mean)")
                for ((cores, byName) in gains) {
                    say(cores)
                    for ((name, logs) in byName.toSortedMap(compareBy { n -> PROGRAMS.indexOfFirst { it.name == n } }))
                        say("  %-7s %.2f  (%d files)".fmt(name, exp(logs.average()), logs.size))
                }
            }
            say("\nDone. Run it again if the phone was warm.")
            runOnUiThread { pick.isEnabled = true }
        }
    }

    private fun String.fmt(vararg a: Any?) = String.format(Locale.ROOT, this, *a)

    private fun say(s: String) = runOnUiThread { log.append(s + "\n") }

    private fun nameOf(uri: Uri): String =
        contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
            ?.use { if (it.moveToFirst()) it.getString(0) else null } ?: "file"

    private fun exec(cmd: List<String>): Pair<Int, String> {
        val p = ProcessBuilder(cmd).redirectErrorStream(true).start()
        val out = p.inputStream.bufferedReader().readText().trim()
        return p.waitFor() to out
    }

    private fun path(lib: String) = "${applicationInfo.nativeLibraryDir}/lib$lib.so"

    // Cores grouped by maximum frequency, slowest first, as taskset hex masks.
    private fun clusters(): List<Pair<String, String>> {
        val freq = (0 until 32).mapNotNull { cpu ->
            val f = File("/sys/devices/system/cpu/cpu$cpu/cpufreq/cpuinfo_max_freq")
            val khz = try { f.readText().trim().toLong() } catch (e: Exception) { null }
            khz?.let { cpu to it }
        }
        return freq.groupBy({ it.second }, { it.first }).toSortedMap().map { (khz, cpus) ->
            val mask = cpus.fold(0L) { m, c -> m or (1L shl c) }
            "cpu ${cpus.joinToString(",")} @ %.2f GHz".fmt(khz / 1e6) to java.lang.Long.toHexString(mask)
        }
    }

    // mp3lab rounds differently from FFmpeg: its samples are compared one by one, not by hash.
    private fun compareSamples(file: String) {
        val ref = File(cacheDir, "ref.f32")
        try {
            val (code, out) = exec(listOf(path("bench_stock"), file, "1", "mp3float", ref.absolutePath))
            if (code != 0) throw RuntimeException("dump exit $code: ${out.takeLast(300)}")
            val (code2, out2) = exec(listOf(path("bench_mp3lab"), "compare", file, ref.absolutePath))
            say("mp3lab against stock: ${out2.takeLast(300)}" + if (code2 == 0) "" else "  NOT THE SAME LENGTH")
        } finally {
            ref.delete()
        }
    }

    private fun bench(file: String, gains: MutableMap<String, HashMap<String, MutableList<Double>>>) {
        val size = File(file).length()
        compareSamples(file)
        for ((label, mask) in clusters().ifEmpty { listOf("unpinned" to "") }) {
            val pinned = mask.isNotEmpty() && exec(listOf("taskset", mask, "true")).first == 0
            val cores = label + if (pinned) "" else " (NOT pinned)"
            say("\n$cores")
            val best = HashMap<String, Double>()
            val hashes = HashMap<String, String>()
            var seconds = 0.0
            // Interleaved, with a rotating order, so that heat affects all builds alike.
            for (round in 0 until ROUNDS) {
                for (k in PROGRAMS.indices) {
                    val p = PROGRAMS[(k + round) % PROGRAMS.size]
                    val cmd = listOf(path(p.lib)) + p.args(file) + "$REPS"
                    val (code, out) = exec(if (pinned) listOf("taskset", mask) + cmd else cmd)
                    val m = RESULT.find(out)
                    if (code != 0 || m == null) throw RuntimeException("${p.name} exit $code: ${out.takeLast(300)}")
                    best[p.name] = minOf(best[p.name] ?: 1e18, m.groupValues[1].toDouble())
                    if (p.name == "stock") seconds = m.groupValues[2].toDouble()
                    HASH.find(out)?.let { hashes[p.name] = it.groupValues[1] }
                }
                Thread.sleep(PAUSE_MS)
            }
            val stock = best.getValue("stock")
            say("%.0f s of audio, %.0f kbps with tags".fmt(seconds, size * 8 / seconds / 1000))
            for (p in PROGRAMS) {
                val ms = best.getValue(p.name)
                say("%-7s %8.1f ms %5.0fx  %.2f".fmt(p.name, ms, seconds * 1000 / ms, stock / ms))
                if (p.name != "stock")
                    gains.getOrPut(cores) { HashMap() }.getOrPut(p.name) { ArrayList() }.add(ln(stock / ms))
            }
            if (hashes.values.toSet().size != 1) say("THE FFMPEG BUILDS DIFFER: $hashes")
        }
    }

    companion object {
        private val PROGRAMS = listOf(
            Program("stock", "bench_stock") { listOf(it) },
            Program("fast11", "bench_fast11") { listOf(it) },
            Program("fast10", "bench_fast10") { listOf(it) },
            Program("mp3lab", "bench_mp3lab") { listOf("bench", it) },
        )
        val RESULT = Regex("([0-9.]+) ms .*seconds=([0-9.]+)")
        val HASH = Regex("hash=([0-9a-f]+)")
        const val ROUNDS = 5
        const val REPS = 3
        const val PAUSE_MS = 1000L
    }
}
