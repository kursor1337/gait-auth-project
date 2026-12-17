package edu.spbstu.gait.domain

internal sealed interface GaitSession {
    enum class Failure { SENSOR, MODEL, PROCESSING }

    data object Idle : GaitSession
    data object Loading : GaitSession
    data class Active(val samples: Int, val decision: GaitDecision?) : GaitSession
    data class Recording(val summary: RecordingSummary) : GaitSession
    data class Failed(val reason: Failure) : GaitSession
}
