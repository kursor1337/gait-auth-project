package edu.spbstu.gait

import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.window.ComposeUIViewController
import edu.spbstu.gait.data.AccelerometerUnavailable
import edu.spbstu.gait.data.CoreMotionAccelerometer
import edu.spbstu.gait.data.CsvRecordings
import edu.spbstu.gait.domain.RecordingSummary
import okio.Path.Companion.toPath
import platform.Foundation.NSApplicationSupportDirectory
import platform.Foundation.NSSearchPathForDirectoriesInDomains
import platform.Foundation.NSURL
import platform.Foundation.NSUserDomainMask
import platform.UIKit.UIActivityViewController
import platform.UIKit.UIViewController
import platform.UIKit.popoverPresentationController
import edu.spbstu.gait.data.KTensorFlowGaitModel
import edu.spbstu.gait.domain.AnalyzeGait
import edu.spbstu.gait.domain.GaitDecision
import edu.spbstu.gait.domain.GaitSession
import edu.spbstu.gait.presentation.GaitScreen
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.launch
import platform.Foundation.NSNotificationCenter
import platform.Foundation.NSOperationQueue
import platform.UIKit.UIApplicationDidEnterBackgroundNotification

fun MainViewController(): UIViewController {
    lateinit var controller: UIViewController
    controller = ComposeUIViewController {
        val scope = rememberCoroutineScope()
        val session = remember(scope) { IosGaitSession(scope) }
        val state by session.state.collectAsState()
        val saved by session.recordings.saved.collectAsState()
        DisposableEffect(session) {
            val notifications = NSNotificationCenter.defaultCenter
            val observer = notifications.addObserverForName(
                UIApplicationDidEnterBackgroundNotification, null, NSOperationQueue.mainQueue
            ) { session.stop() }
            onDispose {
                notifications.removeObserver(observer)
                session.stop()
            }
        }
        GaitScreen(
            state = state,
            onStart = { session.start(recording = false) },
            onStop = session::stop,
            onRecord = { session.start(recording = true) },
            saved = saved,
            onExport = {
                saved?.let { recording ->
                    val url = NSURL.fileURLWithPath(recording.path.toString())
                    val share = UIActivityViewController(listOf(url), null)
                    share.popoverPresentationController?.sourceView = controller.view
                    controller.presentViewController(share, animated = true, completion = null)
                }
            },
        )
    }
    return controller
}

private class IosGaitSession(private val scope: CoroutineScope) {
    val state = MutableStateFlow<GaitSession>(GaitSession.Idle)
    private val accelerometer = CoreMotionAccelerometer()
    private val directory = NSSearchPathForDirectoriesInDomains(
        NSApplicationSupportDirectory, NSUserDomainMask, true,
    ).first() as String
    val recordings = CsvRecordings(directory.toPath() / "recordings", accelerometer)
    private val analyze = AnalyzeGait(accelerometer, KTensorFlowGaitModel::open)
    private var job: Job? = null

    fun start(recording: Boolean) {
        if (job?.isCompleted == false) return
        state.value = if (recording) GaitSession.Recording(RecordingSummary()) else GaitSession.Loading
        job = scope.launch {
            var lastDecision: GaitDecision? = null
            try {
                if (recording) {
                    recordings.record().flowOn(Dispatchers.Default).collect { state.value = GaitSession.Recording(it) }
                    state.value = GaitSession.Idle
                    return@launch
                }
                analyze().flowOn(Dispatchers.Default).collect { update ->
                    lastDecision = update.decision ?: lastDecision
                    state.value = GaitSession.Active(update.samples, lastDecision)
                }
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (error: Exception) {
                println("GaitAuth: ${error.message}")
                val reason = when {
                    error is AccelerometerUnavailable -> GaitSession.Failure.SENSOR
                    state.value == GaitSession.Loading -> GaitSession.Failure.MODEL
                    else -> GaitSession.Failure.PROCESSING
                }
                state.value = GaitSession.Failed(reason)
            }
        }
    }

    fun stop() {
        job?.cancel()
        state.value = GaitSession.Idle
    }
}
