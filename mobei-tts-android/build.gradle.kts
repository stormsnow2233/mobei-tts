plugins {
    id("com.android.library")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.storm.mobei.tts.android"
    compileSdk = 35
    buildToolsVersion = "35.0.0"

    defaultConfig {
        minSdk = 24
        consumerProguardFiles("consumer-rules.pro")
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

kotlin {
    compilerOptions {
        jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17)
    }
}

dependencies {
    api(project(":mobei-tts-core"))
    val customOrtAar = rootProject.file("libs")
        .listFiles { _, name -> name.startsWith("onnxruntime-android-") && name.endsWith(".aar") }
        ?.firstOrNull()
    if (customOrtAar != null) {
        api(files(customOrtAar))
    } else {
        api("com.microsoft.onnxruntime:onnxruntime-android:1.23.0")
    }
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.8.1")
    implementation("com.squareup.okhttp3:okhttp:4.12.0")
    implementation("org.apache.commons:commons-compress:1.26.1")
}
