package net.mp3lab.bench

import android.app.Activity
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Intent
import android.graphics.Typeface
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.provider.OpenableColumns
import android.view.View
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
    private lateinit var stop: Button
    private lateinit var bar: ProgressBar
    private lateinit var status: TextView

    // written by the worker thread, shown by `tick` every half second
    @Volatile private var doing = ""
    @Volatile private var step = 0
    @Volatile private var steps = 1
    @Volatile private var etaAt = 0L // when this kind of core should be done, 0 if unknown
    @Volatile private var stopped = false
    @Volatile private var process: Process? = null
    private var started = 0L
    private val handler = Handler(Looper.getMainLooper())
    private val tick = object : Runnable {
        override fun run() {
            val now = SystemClock.elapsedRealtime()
            val left = if (etaAt > 0) ", about ${clock(maxOf(0, etaAt - now))} left on these cores" else ""
            bar.max = steps
            bar.progress = step
            status.text = "$doing\nrun ${minOf(step + 1, steps)} of $steps, ${clock(now - started)} elapsed$left"
            handler.postDelayed(this, 500)
        }
    }

    private class Stopped : Exception()

    /** One program of jniLibs; `args` go before the number of repetitions. */
    private class Program(val name: String, val lib: String, val args: (String) -> List<String>)

    override fun onCreate(saved: Bundle?) {
        super.onCreate(saved)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(24, 24, 24, 24)
            fitsSystemWindows = true
        }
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
        stop = Button(this).apply {
            text = "Stop"
            setOnClickListener { halt() }
        }
        bar = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal)
        status = TextView(this).apply { textSize = 14f }
        for (v in listOf(pick, stop, copy, bar, status)) root.addView(v)
        root.addView(ScrollView(this).apply { addView(log) },
            LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f))
        setContentView(root)
        show(false)
    }

    override fun onDestroy() {
        halt()
        handler.removeCallbacks(tick)
        super.onDestroy()
    }

    private fun halt() {
        stopped = true
        process?.destroyForcibly()
    }

    private fun show(running: Boolean) {
        pick.isEnabled = !running
        for (v in listOf(stop, bar, status)) v.visibility = if (running) View.VISIBLE else View.GONE
        handler.removeCallbacks(tick)
        if (running) handler.post(tick)
    }

    private fun clock(ms: Long) = "%d:%02d".fmt(ms / 60000, ms / 1000 % 60)

    override fun onActivityResult(request: Int, result: Int, data: Intent?) {
        if (result != RESULT_OK || data == null) return
        val clip = data.clipData
        val uris = if (clip != null) (0 until clip.itemCount).map { clip.getItemAt(it).uri } else listOfNotNull(data.data)
        if (uris.isEmpty()) return
        log.text = ""
        val groups = clusters().ifEmpty { listOf("unpinned" to "") }
        doing = "starting"
        step = 0
        steps = uris.size * groups.size * ROUNDS * PROGRAMS.size
        etaAt = 0
        stopped = false
        started = SystemClock.elapsedRealtime()
        show(true)
        thread {
            say("${Build.MANUFACTURER} ${Build.MODEL} (${Build.HARDWARE}), Android ${Build.VERSION.RELEASE}, app ${packageManager.getPackageInfo(packageName, 0).versionName}")
            // log of the speeds relative to stock, by cores then program, for the summary
            val gains = LinkedHashMap<String, HashMap<String, MutableList<Double>>>()
            for ((i, uri) in uris.withIndex()) {
                if (stopped) break
                val whole = File(cacheDir, "whole.mp3")
                val input = File(cacheDir, "in.mp3")
                val file = if (uris.size > 1) "File ${i + 1} of ${uris.size}: " else ""
                try {
                    doing = "${file}copying"
                    whole.outputStream().use { o -> contentResolver.openInputStream(uri)!!.use { it.copyTo(o) } }
                    say("\n[${i + 1}/${uris.size}] ${nameOf(uri)}")
                    val (code, out) = exec(listOf(path("bench_mp3lab"), "cut", whole.absolutePath, input.absolutePath, "$SECONDS"))
                    if (code != 0) throw RuntimeException("cannot read it as MP3: ${out.takeLast(300)}")
                    if (input.length() < whole.length()) say("only its first $SECONDS s are used")
                    whole.delete()
                    bench(input.absolutePath, file, groups, gains)
                } catch (e: Exception) {
                    if (!stopped) say("ERROR: ${e.message}")
                }
                whole.delete()
                input.delete()
                step = (i + 1) * groups.size * ROUNDS * PROGRAMS.size
            }
            if (uris.size > 1) {
                say("\nAll files, speed relative to stock (geometric mean)")
                for ((cores, byName) in gains) {
                    say(cores)
                    for ((name, logs) in byName.toSortedMap(compareBy { n -> PROGRAMS.indexOfFirst { it.name == n } }))
                        say("  %-7s %.2f  (%d files)".fmt(name, exp(logs.average()), logs.size))
                }
            }
            say(if (stopped) "\nStopped." else "\nDone. Run it again if the phone was warm.")
            runOnUiThread { show(false) }
        }
    }

    private fun String.fmt(vararg a: Any?) = String.format(Locale.ROOT, this, *a)

    private fun say(s: String) = runOnUiThread { log.append(s + "\n") }

    private fun nameOf(uri: Uri): String =
        contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
            ?.use { if (it.moveToFirst()) it.getString(0) else null } ?: "file"

    private fun exec(cmd: List<String>): Pair<Int, String> {
        val p = ProcessBuilder(cmd).redirectErrorStream(true).start()
        process = p
        if (stopped) p.destroyForcibly() // stopped before `process` was set
        try {
            val out = p.inputStream.bufferedReader().readText().trim()
            val code = p.waitFor()
            if (stopped) throw Stopped()
            return code to out
        } finally {
            process = null
        }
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

    private fun bench(file: String, prefix: String, groups: List<Pair<String, String>>, gains: MutableMap<String, HashMap<String, MutableList<Double>>>) {
        val size = File(file).length()
        doing = "${prefix}comparing the samples"
        compareSamples(file)
        for ((label, mask) in groups) {
            val pinned = mask.isNotEmpty() && exec(listOf("taskset", mask, "true")).first == 0
            val cores = label + if (pinned) "" else " (NOT pinned)"
            say("\n$cores")
            val best = HashMap<String, Double>()
            val hashes = HashMap<String, String>()
            var seconds = 0.0
            // Interleaved, with a rotating order, so that heat affects all builds alike.
            val begin = SystemClock.elapsedRealtime()
            for (round in 0 until ROUNDS) {
                for (k in PROGRAMS.indices) {
                    val p = PROGRAMS[(k + round) % PROGRAMS.size]
                    doing = "$prefix$label, round ${round + 1} of $ROUNDS, ${p.name}"
                    val cmd = listOf(path(p.lib)) + p.args(file) + "$REPS"
                    val (code, out) = exec(if (pinned) listOf("taskset", mask) + cmd else cmd)
                    val m = RESULT.find(out)
                    if (code != 0 || m == null) throw RuntimeException("${p.name} exit $code: ${out.takeLast(300)}")
                    best[p.name] = minOf(best[p.name] ?: 1e18, m.groupValues[1].toDouble())
                    if (p.name == "stock") seconds = m.groupValues[2].toDouble()
                    HASH.find(out)?.let { hashes[p.name] = it.groupValues[1] }
                    step++
                }
                Thread.sleep(PAUSE_MS)
                val now = SystemClock.elapsedRealtime()
                etaAt = now + (now - begin) / (round + 1) * (ROUNDS - round - 1)
            }
            etaAt = 0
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
        const val SECONDS = 180 // of each file
    }
}
