plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "ai.flymind.chat"
    compileSdk = 35
    defaultConfig {
        applicationId = "ai.flymind.chat"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "0.1"
        ndk { abiFilters += listOf("arm64-v8a") }                 // phones; add "x86_64" for an emulator
    }
    sourceSets["main"].assets.srcDirs("../assets/chat")          // scripts/chat_export.py: <size>.pte, <size>.json
    androidResources { noCompress += listOf("pte") }
    buildTypes {
        release {
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName("debug")     // installable by adb or from the file; not for a store
        }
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
    // The programs are exported with ExecuTorch 1.5.1 (scripts/chat_export.py): keep these in step.
    implementation("org.pytorch:executorch-android:1.5.1")
    implementation("androidx.core:core-ktx:1.13.1")
}
