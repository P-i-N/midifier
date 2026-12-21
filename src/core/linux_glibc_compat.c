// Portable Linux x86_64 glibc math symbol-version shim.
// Redirects C23 libm symbols emitted by newer build containers (e.g. glibc 2.43/2.44 inside
// Flatpak SDKs, including ExternalProject archives like libshaderc_combined.a) to their
// baseline GLIBC_2.2.5 symbols so compiled binaries run natively on older host distros (SteamOS, Ubuntu LTS).

#if defined(__linux__)
#include <features.h>
#endif

#if defined(__linux__) && defined(__x86_64__) && defined(__GLIBC__)

__asm__(".symver midifier_cosh_225, cosh@GLIBC_2.2.5");
__asm__(".symver midifier_sinh_225, sinh@GLIBC_2.2.5");
__asm__(".symver midifier_acosf_225, acosf@GLIBC_2.2.5");
__asm__(".symver midifier_atan2f_225, atan2f@GLIBC_2.2.5");
__asm__(".symver midifier_log10f_225, log10f@GLIBC_2.2.5");
__asm__(".symver midifier_sqrtf_225, sqrtf@GLIBC_2.2.5");

extern double midifier_cosh_225(double x);
extern double midifier_sinh_225(double x);
extern float  midifier_acosf_225(float x);
extern float  midifier_atan2f_225(float y, float x);
extern float  midifier_log10f_225(float x);
extern float  midifier_sqrtf_225(float x);

double __wrap_cosh(double x)           { return midifier_cosh_225(x); }
double __wrap_sinh(double x)           { return midifier_sinh_225(x); }
float  __wrap_acosf(float x)           { return midifier_acosf_225(x); }
float  __wrap_atan2f(float y, float x) { return midifier_atan2f_225(y, x); }
float  __wrap_log10f(float x)          { return midifier_log10f_225(x); }
float  __wrap_sqrtf(float x)           { return midifier_sqrtf_225(x); }

#else
typedef int midifier_glibc_compat_unused_tu;
#endif
