# SuBSENSE integration notes

SuBSENSE is not one of OpenCV's standard Python background subtractors. Public reference projects expose C++ source; the Python wrapper at https://github.com/ethereon/subsense calls a compiled shared library through ctypes. Its wrapper expects a native library named libSubsense. Building it requires a compatible C++ toolchain and OpenCV development libraries.

## Important distinction
The current `src/run_video.py` script implements OpenCV MOG2 and simple frame differencing. It does not implement SuBSENSE's LBSP descriptors or self-balanced local sensitivity feedback. These are baseline workflows and must not be reported as SuBSENSE output.

## Reference implementations
- https://github.com/clxiao/subsense
- https://github.com/ethereon/subsense

Review upstream source and licensing before copying or modifying code. The wrapper's build configuration is old and may need compatibility work with current compilers and OpenCV versions.

## Integration checklist
1. Review the upstream code and license.
2. Install a compatible C++ compiler, CMake and OpenCV development package.
3. Build the native shared library using the upstream build instructions.
4. Place the library where the Python wrapper can load it, or configure its library path.
5. Confirm frames are contiguous uint8 arrays in the expected colour layout and that frame dimensions stay constant.
6. Test on a short clip and confirm mask dimensions match the input.
7. Record compiler, OpenCV, Python and operating-system versions.

## Suggested evaluation
Use the same video frames and resolution for every method. For quantitative evaluation, use matching ground-truth masks. Report precision, recall, F1, IoU and processing FPS, together with sequence name, frame range and parameter settings. If SuBSENSE cannot be built, report that as a limitation and present baseline experiments separately. Do not invent benchmark scores.
