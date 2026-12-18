// Prints the Debug CRT's default report modes (1 file, 2 debugger, 4 window).
#include <crtdbg.h>
#include <cstdio>
int main() {
    std::printf("_CRT_WARN=%d _CRT_ERROR=%d _CRT_ASSERT=%d\n", _CrtSetReportMode(_CRT_WARN, _CRTDBG_REPORT_MODE),
                _CrtSetReportMode(_CRT_ERROR, _CRTDBG_REPORT_MODE), _CrtSetReportMode(_CRT_ASSERT, _CRTDBG_REPORT_MODE));
}
