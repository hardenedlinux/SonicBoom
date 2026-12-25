# Historical operator-generation inputs (retired)

The former `native-torch` operator implementation and its build-time
`SonicCross` (`guild torchgen`) generator were removed. SonicBoom's Layer 1
adapter is now a self-contained pure C++23 implementation in `core/layer1/`,
so this directory is no longer part of the build.

The frozen `native/native_functions.yaml` snapshot and `SONICCROSS.lock` are
kept only as historical reference for the retired operator set; nothing reads
them during configure, build, or test.
