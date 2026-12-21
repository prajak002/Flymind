plugins {
    id("com.android.library")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "ai.flymind.device"
    compileSdk = 35
    defaultConfig {
        minSdk = 26
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
}

dependencies {
    // The training programs are exported with ExecuTorch 1.5.1 (scripts/device_export.py): keep these in step.
    api("org.pytorch:executorch-android:1.5.1")
    implementation("androidx.core:core-ktx:1.13.1")
}
