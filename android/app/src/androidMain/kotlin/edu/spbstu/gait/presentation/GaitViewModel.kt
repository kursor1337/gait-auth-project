package edu.spbstu.gait.presentation

import androidx.lifecycle.ViewModel
import edu.spbstu.gait.domain.GaitSession
import kotlinx.coroutines.flow.StateFlow

internal class GaitViewModel(val state: StateFlow<GaitSession>) : ViewModel()
