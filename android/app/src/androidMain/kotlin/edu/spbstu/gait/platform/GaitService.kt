package edu.spbstu.gait.platform

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Intent
import android.os.IBinder
import android.util.Log
import edu.spbstu.gait.GaitApplication
import edu.spbstu.gait.data.AccelerometerUnavailable
import edu.spbstu.gait.domain.GaitDecision
import edu.spbstu.gait.domain.GaitSession
import edu.spbstu.gait.domain.RecordingSummary
import edu.spbstu.gait.presentation.MainActivity
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.launch

class GaitService : Service() {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private val graph get() = application as GaitApplication
    private var started = false

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == STOP) {
            stopSelf()
            return START_NOT_STICKY
        }
        if (started) return START_NOT_STICKY
        started = true
        val recording = intent?.action == RECORD
        startForeground(1, createNotification(recording))
        graph.session.value = if (recording) GaitSession.Recording(RecordingSummary()) else GaitSession.Loading
        scope.launch {
            var lastDecision: GaitDecision? = null
            try {
                if (recording) {
                    graph.recordings.record().flowOn(Dispatchers.IO).collect {
                        graph.session.value = GaitSession.Recording(it)
                    }
                    stopSelf()
                    return@launch
                }
                graph.analyzeGait().flowOn(Dispatchers.Default).collect { update ->
                    update.decision?.let {
                        lastDecision = it
                        Log.i("GaitAuth", "Sensor window evaluated in ${it.milliseconds} ms")
                    }
                    graph.session.value = GaitSession.Active(update.samples, lastDecision)
                }
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (error: Exception) {
                fail(error)
            } catch (error: LinkageError) {
                fail(error)
            }
        }
        return START_NOT_STICKY
    }

    private fun fail(error: Throwable) {
        val reason = when {
            error is AccelerometerUnavailable -> GaitSession.Failure.SENSOR
            graph.session.value == GaitSession.Loading -> GaitSession.Failure.MODEL
            else -> GaitSession.Failure.PROCESSING
        }
        Log.e("GaitAuth", "Session failed: $reason", error)
        graph.session.value = GaitSession.Failed(reason)
        stopSelf()
    }

    private fun createNotification(recording: Boolean): Notification {
        val notifications = getSystemService(NotificationManager::class.java)
        notifications.createNotificationChannel(
            NotificationChannel(CHANNEL, "Сессия анализа походки", NotificationManager.IMPORTANCE_LOW)
        )
        val flags = PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        val open = PendingIntent.getActivity(this, 0, Intent(this, MainActivity::class.java), flags)
        val stop = PendingIntent.getService(this, 0, Intent(this, GaitService::class.java).setAction(STOP), flags)
        return Notification.Builder(this, CHANNEL)
            .setSmallIcon(android.R.drawable.ic_menu_compass)
            .setContentTitle(if (recording) "Запись акселерометра" else "Анализ походки включён")
            .setContentText("Акселерометр обрабатывается на устройстве")
            .setContentIntent(open)
            .setOngoing(true)
            .addAction(Notification.Action.Builder(null, "Остановить", stop).build())
            .build()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onDestroy() {
        scope.cancel()
        if (graph.session.value !is GaitSession.Failed) graph.session.value = GaitSession.Idle
        stopForeground(STOP_FOREGROUND_REMOVE)
        super.onDestroy()
    }

    companion object {
        const val RECORD = "edu.spbstu.gait.RECORD"
        private const val STOP = "edu.spbstu.gait.STOP"
        private const val CHANNEL = "gait_monitoring"
    }
}
