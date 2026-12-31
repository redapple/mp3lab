plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}
android {
    namespace = "net.mp3lab.bench"
    compileSdk = 34
    defaultConfig {
        applicationId = "net.mp3lab.bench"
        minSdk = 29
        targetSdk = 34
        versionCode = 3
        versionName = "0.3"
    }
    // the native programs must be extracted to disk to be executed
    packaging { jniLibs { useLegacyPackaging = true } }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
}
