# Android Setup Decisions

Compatibility was checked against Android and Google ARCore documentation on 2026-12-02. Planned baseline for the Android implementation:

- Android Gradle Plugin 9.4.1 with Gradle 9.6.0, JDK 17, and Android Build Tools 36.0.0; AGP 9.4 supports compile SDK through API 37.
- Kotlin 2.4.10 with the matching Compose compiler Gradle plugin and Compose BOM 2026.09.00.
- CameraX 1.7.0 stable.
- ARCore Android SDK 1.56.0; AR is optional, so camera and report features can still work where ARCore is unavailable. AR functionality needs API 24+, support checks, runtime install checks and camera permission.
- ONNX Runtime Mobile version will be selected during model export/runtime integration so its Android ABI and model operator support can be checked together.

The AR view must use one camera owner and synchronized frames. The app will not start an independent CameraX stream while an ARCore camera session is active. Before implementation, verify whether the selected integration uses ARCore's camera image stream or a documented shared Camera2 path; if tracking or alignment is unavailable, retain a clearly labeled 2D fallback.

Official compatibility references:

- [AGP 9.4 release notes](https://developer.android.com/build/releases/agp-9-4-0-release-notes)
- [Compose setup and dependency versions](https://developer.android.com/develop/ui/compose/setup-compose-dependencies-and-compiler)
- [CameraX release notes](https://developer.android.com/jetpack/androidx/releases/camera)
- [ARCore app requirements and runtime checks](https://developers.google.com/ar/develop/java/enable-arcore)
- [ARCore release notes](https://developers.google.com/ar/whatsnew-arcore)

The workspace currently has no Android SDK variables, Gradle or `adb`; `java -version` did not complete during the bounded environment check. Therefore the build configuration is intentionally not marked verified until the Android toolchain is installed and a real Gradle build can run.
