package edu.spbstu.gait

import android.app.Application
import android.hardware.SensorManager
import edu.spbstu.gait.data.AndroidAccelerometer
import edu.spbstu.gait.data.CsvRecordings
import okio.Path.Companion.toOkioPath
import edu.spbstu.gait.data.KTensorFlowGaitModel
import edu.spbstu.gait.domain.AnalyzeGait
import edu.spbstu.gait.domain.GaitSession
import kotlinx.coroutines.flow.MutableStateFlow

class GaitApplication : Application() {
    internal val session = MutableStateFlow<GaitSession>(GaitSession.Idle)

    private val accelerometer by lazy { AndroidAccelerometer(getSystemService(SensorManager::class.java)) }
    internal val recordings by lazy { CsvRecordings(filesDir.toOkioPath() / "recordings", accelerometer) }

    internal val analyzeGait by lazy {
        AnalyzeGait(accelerometer) {
            KTensorFlowGaitModel.open()
        }
    }
}
