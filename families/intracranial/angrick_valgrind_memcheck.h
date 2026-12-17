/* valgrind/memcheck.h for building LPCNet's sources into Angrick et al.'s extension (E10.2).
 *
 * The authors' extensions/lpcnet/setup.py compiles LPCNet/src/ceps_vq_train.c (xiph/LPCNet@2159b4f), a codebook
 * training tool that includes <valgrind/memcheck.h> for one client request, VALGRIND_CHECK_MEM_IS_DEFINED. Outside
 * valgrind that request does nothing and evaluates to 0. The A100 nodes have no valgrind headers, so setup.sh installs
 * this file as extensions/lpcnet/valgrind/memcheck.h (setup.py puts "." on the include path): the same no-op, without
 * valgrind. Nothing the decoder runs calls it; the tool's main() is never entered from Python.
 */
#ifndef SYNAPTEXT_VALGRIND_MEMCHECK_STUB_H
#define SYNAPTEXT_VALGRIND_MEMCHECK_STUB_H
#define VALGRIND_CHECK_MEM_IS_DEFINED(addr, len) ((void)(addr), (void)(len), 0)
#endif
