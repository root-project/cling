//------------------------------------------------------------------------------
// CLING - the C++ LLVM-based InterpreterG :)
//
// This file is dual-licensed: you can choose to license it under the University
// of Illinois Open Source License or the GNU Lesser General Public License. See
// LICENSE.TXT for details.
//------------------------------------------------------------------------------

// RUN: cat %s | %cling 2>&1 | FileCheck %s
// UNSUPPORTED: system-windows

// A valid C string that ends shortly before the end of a memory mapping
// was reported as invalid address.
// root-project/root#24566

#include <sys/mman.h>
#include <unistd.h>
#include <cstring>
#include <string>

// Place a string of length Len at the very end of a mapping, followed by an
// unmapped hole larger than the printer's 10000 character limit, and check
// that it is printed correctly.
bool printAtEndOfMapping(size_t Len) {
  const size_t P = ::sysconf(_SC_PAGESIZE);
  const size_t Size = ((Len + 1 + P - 1) / P) * P;
  const size_t Hole = ((16384 + P - 1) / P) * P;
  char* M = (char*) ::mmap(nullptr, Size + Hole, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (M == MAP_FAILED)
    return false;
  ::munmap(M + Size, Hole);
  char* Str = M + Size - Len - 1;
  std::memset(Str, 'x', Len);
  Str[Len] = 0;
  const char* CStr = Str;
  const std::string Printed = cling::printValue(&CStr);
  ::munmap(M, Size);
  return Printed == "\"" + std::string(Len, 'x') + "\"";
}

printAtEndOfMapping(10)
// CHECK: (bool) true

// Crosses several 1 KiB blocks, but stays below the 10000 character limit.
printAtEndOfMapping(5000)
// CHECK-NEXT: (bool) true
