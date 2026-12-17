package edu.spbstu.gait.presentation

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import edu.spbstu.gait.data.RecordedCsv
import edu.spbstu.gait.domain.GaitSession
import edu.spbstu.gait.domain.RecordingSummary
import edu.spbstu.gait.domain.GaitWindow
import kotlin.math.roundToLong

@Composable
internal fun GaitScreen(
    state: GaitSession,
    onStart: () -> Unit,
    onStop: () -> Unit,
    onRecord: () -> Unit,
    saved: RecordedCsv?,
    onExport: () -> Unit,
) {
    val running = state is GaitSession.Active || state == GaitSession.Loading || state is GaitSession.Recording
    MaterialTheme(colorScheme = if (isSystemInDarkTheme()) darkColorScheme() else lightColorScheme()) {
        Scaffold { insets ->
            Column(
                modifier = Modifier.fillMaxSize().padding(insets).verticalScroll(rememberScrollState()).padding(24.dp),
                verticalArrangement = Arrangement.spacedBy(16.dp),
            ) {
                Text("Аутентификация по походке", style = MaterialTheme.typography.headlineMedium)
                Text("Демонстрационный профиль WISDM №32\n20 Гц · окно 10 с · шаг 5 с")
                Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                    Button(onClick = onStart, enabled = !running, modifier = Modifier.weight(1f)) {
                        Text("Начать сессию")
                    }
                    OutlinedButton(onClick = onStop, enabled = running, modifier = Modifier.weight(1f)) {
                        Text("Остановить")
                    }
                }
                Card(modifier = Modifier.fillMaxWidth()) {
                    Column(Modifier.padding(20.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                        when (state) {
                            GaitSession.Idle -> Text("Сессия остановлена")
                            GaitSession.Loading -> Text("Загрузка модели…")
                            is GaitSession.Failed -> Text(
                                when (state.reason) {
                                    GaitSession.Failure.SENSOR -> "Акселерометр недоступен"
                                    GaitSession.Failure.MODEL -> "Не удалось запустить модель"
                                    GaitSession.Failure.PROCESSING -> "Ошибка обработки сигнала"
                                },
                                color = MaterialTheme.colorScheme.error,
                            )
                            is GaitSession.Recording -> {
                                Text("Запись акселерометра")
                                RecordingDetails(state.summary)
                            }
                            is GaitSession.Active -> {
                                state.decision?.let { decision ->
                                    Text(
                                        if (decision.accepted) "Профиль совпал" else "Профиль не совпал",
                                        style = MaterialTheme.typography.titleLarge,
                                    )
                                    Text(
                                        "Оценка ${decimal(decision.score.toDouble(), 8)} · порог ${decimal(decision.threshold, 8)}" +
                                            "\nИнференс ${decimal(decision.milliseconds, 1)} мс"
                                    )
                                }
                                Text("Буфер акселерометра · ${state.samples} из ${GaitWindow.SIZE}")
                                LinearProgressIndicator(
                                    progress = { state.samples.toFloat() / GaitWindow.SIZE },
                                    modifier = Modifier.fillMaxWidth(),
                                )
                            }
                        }
                    }
                }
                OutlinedButton(onClick = onRecord, enabled = !running, modifier = Modifier.fillMaxWidth()) {
                    Text("Записать акселерометр")
                }
                if (saved != null && !running) {
                    saved.summary?.let { RecordingDetails(it) }
                    Button(onClick = onExport, modifier = Modifier.fillMaxWidth()) { Text("Экспорт CSV") }
                }
            }
        }
    }
}

@Composable
private fun RecordingDetails(summary: RecordingSummary) {
    val rate = summary.measuredHz?.let { "${decimal(it, 1)} Гц" } ?: "—"
    Text("Отсчёты ${summary.samples} · частота $rate")
    Text("Разрывы > 150 мс · ${summary.gaps} · максимум ${decimal(summary.maxGapMs, 1)} мс")
    Text("Пригодные окна · ${summary.windows}")
    if (summary.invalidSamples + summary.clockResets + summary.duplicateTimestamps > 0) {
        Text("Дубли ${summary.duplicateTimestamps} · сбросы ${summary.clockResets} · ошибки ${summary.invalidSamples}")
    }
}

private fun decimal(value: Double, places: Int): String {
    val scale = if (places == 8) 100_000_000L else 10L
    val units = (value * scale).roundToLong()
    return "${units / scale}.${(units % scale).toString().padStart(places, '0')}"
}
