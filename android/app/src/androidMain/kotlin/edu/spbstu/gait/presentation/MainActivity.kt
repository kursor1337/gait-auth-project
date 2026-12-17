package edu.spbstu.gait.presentation

import android.content.Intent
import android.os.Bundle
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.lifecycle.lifecycleScope
import java.io.File
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.initializer
import androidx.lifecycle.viewmodel.viewModelFactory
import edu.spbstu.gait.GaitApplication
import edu.spbstu.gait.platform.GaitService

class MainActivity : ComponentActivity() {
    private val graph get() = application as GaitApplication
    private val export = registerForActivityResult(ActivityResultContracts.CreateDocument("text/csv")) { uri ->
        val recording = graph.recordings.saved.value ?: return@registerForActivityResult
        if (uri != null) lifecycleScope.launch {
            val message = withContext(Dispatchers.IO) {
                try {
                    val output = contentResolver.openOutputStream(uri)
                        ?: error("CSV export destination is unavailable")
                    output.use { stream ->
                        File(recording.path.toString()).inputStream().use { it.copyTo(stream) }
                    }
                    "CSV сохранён"
                } catch (_: java.io.IOException) {
                    "Не удалось сохранить CSV"
                } catch (_: SecurityException) {
                    "Нет доступа к выбранному файлу"
                } catch (_: IllegalStateException) {
                    "Не удалось открыть файл"
                }
            }
            Toast.makeText(this@MainActivity, message, Toast.LENGTH_SHORT).show()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        val service = Intent(this, GaitService::class.java)
        val factory = viewModelFactory {
            initializer { GaitViewModel((application as GaitApplication).session) }
        }
        val model = ViewModelProvider(this, factory)[GaitViewModel::class.java]
        setContent {
            GaitScreen(
                state = model.state.collectAsStateWithLifecycle().value,
                onStart = { startForegroundService(service) },
                onStop = { stopService(service) },
                onRecord = { startForegroundService(Intent(service).setAction(GaitService.RECORD)) },
                saved = graph.recordings.saved.collectAsStateWithLifecycle().value,
                onExport = { graph.recordings.saved.value?.let { export.launch(it.path.name) } },
            )
        }
    }
}
