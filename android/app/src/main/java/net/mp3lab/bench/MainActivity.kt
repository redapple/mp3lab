package net.mp3lab.bench

import android.app.Activity
import android.content.Intent
import android.graphics.Typeface
import android.os.Build
import android.os.Bundle
import android.view.WindowManager
import android.widget.*
import java.io.File
import kotlin.concurrent.thread

class MainActivity : Activity() {
    private lateinit var log: TextView
    private lateinit var pick: Button

    override fun onCreate(saved: Bundle?) {
        super.onCreate(saved)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        val root = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(24, 24, 24, 24) }
        pick = Button(this).apply {
            text = "Choose an MP3 file"
            setOnClickListener {
                startActivityForResult(Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("audio/*"), 1)
            }
        }
        log = TextView(this).apply { typeface = Typeface.MONOSPACE; textSize = 12f; setTextIsSelectable(true) }
        root.addView(pick)
        root.addView(log)
        setContentView(ScrollView(this).apply { addView(root); fitsSystemWindows = true })
    }

    override fun onActivityResult(request: Int, result: Int, data: Intent?) {
        val uri = data?.data ?: return
        if (result != RESULT_OK) return
        log.text = ""
        pick.isEnabled = false
        thread {
            try {
                val input = File(cacheDir, "in.mp3")
                input.outputStream().use { o -> contentResolver.openInputStream(uri)!!.use { it.copyTo(o) } }
                bench(input.absolutePath)
            } catch (e: Exception) {
                say("ERROR: ${e.message}")
            }
            runOnUiThread { pick.isEnabled = true }
        }
    }

    private fun say(s: String) = runOnUiThread { log.append(s + "\n") }

    private fun exec(cmd: List<String>): Pair<Int, String> {
        val p = ProcessBuilder(cmd).redirectErrorStream(true).start()
        val out = p.inputStream.bufferedReader().readText().trim()
        return p.waitFor() to out
    }

    // Cores grouped by maximum frequency, slowest first, as taskset hex masks.
    private fun clusters(): List<Pair<String, String>> {
        val freq = (0 until 32).mapNotNull { cpu ->
            val f = File("/sys/devices/system/cpu/cpu$cpu/cpufreq/cpuinfo_max_freq")
            val khz = try { f.readText().trim().toLong() } catch (e: Exception) { null }
            khz?.let { cpu to it }
        }
        return freq.groupBy({ it.second }, { it.first }).toSortedMap().map { (khz, cpus) ->
            val mask = cpus.fold(0L) { m, c -> m or (1L shl c) }
            "cpu ${cpus.joinToString(",")} @ %.2f GHz".format(khz / 1e6) to java.lang.Long.toHexString(mask)
        }
    }

    private fun bench(file: String) {
        say("${Build.MANUFACTURER} ${Build.MODEL}, ${File(file).length() / 1024} KiB")
        val groups = clusters().ifEmpty { listOf("unpinned" to "") }
        for ((label, mask) in groups) {
            val pinned = mask.isNotEmpty() && exec(listOf("taskset", mask, "true")).first == 0
            say("\n$label" + if (pinned) "" else " (NOT pinned)")
            val best = HashMap<String, Double>()
            val hashes = HashMap<String, String>()
            var seconds = ""
            // Interleaved, with a rotating order, so that heat affects all builds alike.
            for (round in 0 until ROUNDS) {
                for (k in BUILDS.indices) {
                    val (name, lib) = BUILDS[(k + round) % BUILDS.size]
                    val cmd = listOf("${applicationInfo.nativeLibraryDir}/lib$lib.so", file, "$REPS")
                    val (code, out) = exec(if (pinned) listOf("taskset", mask) + cmd else cmd)
                    val m = RESULT.find(out)
                    if (code != 0 || m == null) throw RuntimeException("$name exit $code: ${out.takeLast(300)}")
                    best[name] = minOf(best[name] ?: 1e18, m.groupValues[1].toDouble())
                    seconds = m.groupValues[2]
                    hashes[name] = m.groupValues[3]
                }
                say("round ${round + 1}/$ROUNDS")
                Thread.sleep(PAUSE_MS)
            }
            val stock = best.getValue("stock")
            say("$seconds s of audio")
            for ((name, _) in BUILDS) {
                val ms = best.getValue(name)
                say("%-8s %8.1f ms %5.0fx  %.2f".format(name, ms, seconds.toDouble() * 1000 / ms, stock / ms))
            }
            say("identical output: ${hashes.values.toSet().size == 1}")
        }
        say("\nLast column: speed relative to stock. Run twice if the phone is warm.")
    }

    companion object {
        val BUILDS = listOf("stock" to "bench_stock", "fast11" to "bench_fast11", "fast10" to "bench_fast10")
        val RESULT = Regex("([0-9.]+) ms .*seconds=([0-9.]+) +hash=([0-9a-f]+)")
        const val ROUNDS = 5
        const val REPS = 5
        const val PAUSE_MS = 2000L
    }
}
