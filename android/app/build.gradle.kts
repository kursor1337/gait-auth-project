import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    id("com.android.application") version "9.2.1"
    kotlin("multiplatform") version "2.4.20"
    kotlin("native.cocoapods") version "2.4.20"
    id("org.jetbrains.kotlin.plugin.compose") version "2.4.20"
    id("org.jetbrains.compose") version "1.11.1"
    id("dev.kursor.ktensorflow.link") version "2.0"
}

kotlin {
    androidTarget {
        compilerOptions.jvmTarget.set(JvmTarget.JVM_17)
    }
    iosArm64()
    iosSimulatorArm64()

    cocoapods {
        version = "0.2.0"
        summary = "Shared gait authentication UI and inference"
        homepage = "https://github.com/kursor1337/KTensorFlow"
        name = "GaitApp"
        ios.deploymentTarget = "15.0"
        podfile = project.file("../iosApp/Podfile")
        framework {
            baseName = "GaitApp"
            isStatic = true
        }
    }

    sourceSets {
        commonMain.dependencies {
            implementation(compose.runtime)
            implementation(compose.foundation)
            implementation(compose.ui)
            implementation(compose.components.resources)
            implementation("org.jetbrains.compose.material3:material3:1.9.0")
            implementation("org.jetbrains.kotlinx:kotlinx-coroutines-core:1.11.0")
            implementation("com.squareup.okio:okio:3.10.2")
            implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.11.0")
            implementation("dev.kursor.ktensorflow:ktensorflow-core:2.0")
            implementation("dev.kursor.ktensorflow:ktensorflow-tensor:2.0")
            implementation("dev.kursor.ktensorflow:ktensorflow-compose:2.0")
        }
        androidMain.dependencies {
            implementation("androidx.activity:activity-compose:1.13.0")
            implementation("androidx.lifecycle:lifecycle-runtime-compose:2.9.2")
            implementation("androidx.lifecycle:lifecycle-viewmodel:2.9.2")
            implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.11.0")
        }
    }
}

android {
    namespace = "edu.spbstu.gait"
    compileSdk = 37
    defaultConfig {
        applicationId = "edu.spbstu.gait"
        minSdk = 26
        targetSdk = 36
        versionCode = 2
        versionName = "0.2"
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

val modelFiles = listOf("wisdm_cnn_owner32.tflite", "wisdm_cnn_owner32.json")
val packageModel by tasks.registering(Sync::class) {
    val artifacts = modelFiles.map { rootProject.file("../results/$it") }
    inputs.files(artifacts)
    from(artifacts) { into("files") }
    into(layout.buildDirectory.dir("generated/gaitResources"))
    doFirst {
        artifacts.forEach { check(it.isFile) { "Missing model artifact: ${it.name}" } }
    }
}
compose.resources {
    packageOfResClass = "edu.spbstu.gait.resources"
    customDirectory(sourceSetName = "commonMain", directoryProvider = layout.dir(packageModel.map { it.destinationDir }))
}
