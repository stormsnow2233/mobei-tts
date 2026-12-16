plugins {
    id("org.jetbrains.kotlin.jvm")
    application
}

java {
    sourceCompatibility = JavaVersion.VERSION_17
    targetCompatibility = JavaVersion.VERSION_17
}

kotlin {
    compilerOptions {
        jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17)
    }
}

application {
    mainClass.set(
        providers.gradleProperty("mainClass")
            .getOrElse("com.storm.mobei.demo.DemoMainKt")
    )
}

dependencies {
    implementation(project(":mobei-tts-core"))
    implementation("com.microsoft.onnxruntime:onnxruntime:1.23.0")
    implementation("org.json:json:20240303")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-core:1.8.1")
}
