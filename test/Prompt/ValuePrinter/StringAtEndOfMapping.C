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

// Place a string of length Len at the very end of a mapping, followed by an
// unmapped region that was inhibiting value printing before.
// Note that the returned string needs to be printed directly to avoid that
// the unmapped region gets mapped again.
const char* stringAtEndOfMapping(size_t Len, char First) {
  const size_t P = ::sysconf(_SC_PAGESIZE);
  const size_t Size = ((Len + P) / P) * P;
  const size_t Hole = ((16384 + P - 1) / P) * P;
  char* M = static_cast<char*>(::mmap(nullptr, Size + Hole, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  if (M == MAP_FAILED)
    return nullptr;
  ::munmap(M + Size, Hole);

  char* str = M + Size - Len - 1;
  std::memset(str, 'x', Len);
  str[0] = First;
  str[Len-1] = 'y';
  str[Len] = 0;
  return str;
}

stringAtEndOfMapping(10, 'a')
// CHECK: (const char *) "a{{x+}}y"

// Cross several 1 KiB blocks, but stay below the 10000 character limit.
stringAtEndOfMapping(5000, 'b')
// CHECK: (const char *) "b{{x+}}y"
