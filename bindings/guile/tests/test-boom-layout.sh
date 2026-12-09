#!/bin/sh
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
#
# The .deb installs the runtime as usr/bin/boom and
# usr/lib/x86_64-linux-gnu/libsonicboom.so.  usr/lib exists too, so a wrapper
# that accepted the first existing directory put the wrong path on
# LD_LIBRARY_PATH and the packaged library never loaded.  This stages that
# layout and checks the wrapper puts the directory that holds the library on
# the child's LD_LIBRARY_PATH.
#
#   test-boom-layout.sh <bin/boom> <libsonicboom.so> <scheme dir>

set -eu

wrapper=$1
lib=$2
scheme=$3

stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT

mkdir -p "$stage/bin" "$stage/lib/x86_64-linux-gnu" \
         "$stage/share/guile/site/3.0" "$stage/fakebin"
cp "$wrapper" "$stage/bin/boom"
ln -s "$lib" "$stage/lib/x86_64-linux-gnu/libsonicboom.so"
cp -a "$scheme/sonicboom" "$stage/share/guile/site/3.0/"

# A stand-in for guile that reports the dynamic-link path the wrapper chose;
# the real library is not loaded, so the test does not need CUDA or Guile.
cat > "$stage/fakebin/guile" <<'EOF'
#!/bin/sh
echo "$LD_LIBRARY_PATH"
EOF
chmod +x "$stage/fakebin/guile"

paths=$(env -i PATH="$stage/fakebin:/usr/bin:/bin" "$stage/bin/boom" version)
case "$paths" in
  *"$stage/lib/x86_64-linux-gnu"*) ;;
  *)
    echo "boom did not put the library directory on LD_LIBRARY_PATH" >&2
    echo "got: $paths" >&2
    exit 1
    ;;
esac
