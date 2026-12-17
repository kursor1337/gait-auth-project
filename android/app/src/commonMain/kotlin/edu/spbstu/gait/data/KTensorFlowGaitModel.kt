package edu.spbstu.gait.data

import dev.kursor.ktensorflow.ExperimentalKTensorFlowApi
import dev.kursor.ktensorflow.Interpreter
import dev.kursor.ktensorflow.InterpreterOptions
import dev.kursor.ktensorflow.ModelDesc
import dev.kursor.ktensorflow.compose.ComposeUri
import dev.kursor.ktensorflow.tensor.Tensor
import dev.kursor.ktensorflow.tensor.TensorDataType
import dev.kursor.ktensorflow.tensor.TensorShape
import dev.kursor.ktensorflow.tensor.run
import edu.spbstu.gait.domain.GaitModel
import edu.spbstu.gait.domain.GaitWindow
import edu.spbstu.gait.resources.Res
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.double
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.jetbrains.compose.resources.ExperimentalResourceApi

internal class KTensorFlowGaitModel private constructor(
    private val interpreter: Interpreter,
    override val threshold: Double,
) : GaitModel {
    private val input = Tensor(TensorDataType.Float32, TensorShape(1, GaitWindow.SIZE, 3))
    private val output = Tensor(TensorDataType.Float32, TensorShape(1, 1))

    override fun score(window: Array<FloatArray>): Float {
        for (sample in window.indices) {
            for (axis in 0..2) input.setFlat(sample * 3 + axis, window[sample][axis])
        }
        interpreter.run(input, output)
        return output.getFlat(0).also { check(it.isFinite()) { "Invalid model score" } }
    }

    override fun close() = interpreter.close()

    companion object {
        private const val MODEL = "files/wisdm_cnn_owner32"

        @OptIn(ExperimentalResourceApi::class, ExperimentalKTensorFlowApi::class)
        suspend fun open(): KTensorFlowGaitModel {
            val metadata = Json.parseToJsonElement(Res.readBytes("$MODEL.json").decodeToString()).jsonObject
            val threshold = metadata.getValue("output").jsonObject.getValue("threshold").jsonPrimitive.double
            check(threshold in 0.0..1.0) { "Invalid model threshold" }
            val runtime = KTensorFlowGaitModel(
                Interpreter(ModelDesc.ComposeUri(Res.getUri("$MODEL.tflite")), InterpreterOptions(numThreads = 1, useXNNPACK = true)),
                threshold,
            )
            try {
                runtime.score(Array(GaitWindow.SIZE) { FloatArray(3) })
                return runtime
            } catch (error: Throwable) {
                runtime.close()
                throw error
            }
        }
    }
}
