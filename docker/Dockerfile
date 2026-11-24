# AERO-F flow solver plus its mesh and post-processing tools, in an Ubuntu 24.04 container.
#
#   docker build -t aero-f docker/                 # from the repository root (GitHub Actions does this on every push
#                                                  #   that changes docker/, see .github/workflows/aero-f-image.yml)
#   scripts/aerof.sh  or  scripts\aerof.ps1        # open a shell in the container with the repository at /work
#
# Build options (--build-arg NAME=value):
#   J=auto      parallel compile jobs; auto = one per 3.2 GB of memory the build can use (one aero-f source file needs
#               3.0 GB), at most one per CPU. A compiler that runs out of memory just stops with "Killed".
#   NATIVE=0    1 = tune the code to the building computer's CPU (faster there, "Illegal instruction" on other CPUs;
#               results also change in the last digits). Keep 0 for images other people download.
#   AEROF_REF   aero-f commit to build. Pinned so that everyone runs the same solver; to update, put a newer commit
#               from https://bitbucket.org/frg/aero-f/commits here.
#
# Contents: aerof.opt (AERO-F), sower (decomposition and merging), partnmesh/partdmesh and the other METIS tools,
# xp2exo (results to Exodus for ParaView), gmsh2top, cd2tet. The AERO suite (Farhat Research Group, Stanford) is
# public domain (aero-f README). Not included: AERO-S (structures), matcher (fluid-structure coupling), libtorch.
#
# Two stages: "build" compiles everything; the final image holds only the programs and the libraries they load.

# ---------------------------------------------------------------------------------------------------------------------
FROM ubuntu:24.04 AS build
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential gfortran flex bison libfl-dev cmake git ca-certificates pkg-config \
        openmpi-bin libopenmpi-dev libopenblas-dev liblapack-dev libscalapack-openmpi-dev \
        libmetis-dev libparmetis-dev libboost-dev libeigen3-dev libcgal-dev libgmp-dev libmpfr-dev \
        libnetcdf-dev libhdf5-dev libexodusii-dev zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

# Sources, at fixed commits (Bitbucket for the FRG codes, GitHub for the Geometric Tools headers aero-f uses).
WORKDIR /src
ARG AEROF_REF=ac936f1e9f342b258d05d14714ceea2f36aebc88
RUN clone() { git clone --quiet "$1" "$2" && git -C "$2" checkout --quiet "$3"; } \
    && clone https://bitbucket.org/frg/aero-f.git   aero-f   "$AEROF_REF" \
    && clone https://bitbucket.org/frg/sower.git    sower    05913f4b21a64a4f3414a1df863eb30fcab35b4b \
    && clone https://bitbucket.org/frg/metis.git    metis    7c1061b072f7eba2a3e5c20223ca8bea9dee19dc \
    && clone https://bitbucket.org/frg/xp2exo.git   xp2exo   37062d927266e8dbee5253e1f1e517b9c7df2d05 \
    && clone https://bitbucket.org/frg/gmsh2top.git gmsh2top bad3a43c47252a3e97a566e11f12050aee2494b8 \
    && clone https://bitbucket.org/frg/cd2tet.git   cd2tet   8d19d83ce28336dee59f1d4430dcbb21f0fd9538 \
    && git clone --quiet --filter=blob:none --sparse --branch GTE-version-8.2 \
           https://github.com/davideberly/GeometricTools.git GeometricTools \
    && git -C GeometricTools sparse-checkout set GTE/Mathematics \
    && echo "aero-f: $(git -C aero-f log -1 --format='%h %cs %s')"

ARG J=auto
ARG NATIVE=0
RUN if [ "$J" = auto ]; then \
        J=$(awk '/MemAvailable/ {print int($2 / (3.2 * 1048576))}' /proc/meminfo); \
        [ "$J" -ge 1 ] || J=1; [ "$J" -le "$(nproc)" ] || J=$(nproc); \
    fi \
    && echo "compile jobs: $J ($(awk '/MemAvailable/ {printf "%.1f", $2/1048576}' /proc/meminfo) GB available, $(nproc) CPUs)" \
    && LIB=/usr/lib/$(gcc -print-multiarch) \
    && if [ "$NATIVE" = 1 ]; then MARCH=ON; else MARCH=OFF; fi \
    # AERO-F. Settings as in the FRG workstation build (Ubuntu 24.04 packages), without libtorch, which only its
    # neural-network reduced-order models use (WITH_TORCH is off by default in aero-f's CMakeLists.txt).
    && cmake -S aero-f -B aero-f/build -DCMAKE_BUILD_TYPE=Release -DBLA_VENDOR=OpenBLAS \
           -DUSE_MARCH_NATIVE=$MARCH -DUSE_CONSISTENT_ORDERING=ON \
           -DWITH_EIGEN3=ON -DEIGEN3_INCLUDE_DIR=/usr/include/eigen3 -DBoost_INCLUDE_DIR=/usr/include \
           -DMETIS_INCLUDES=/usr/include -DMETIS_LIBRARIES=$LIB/libmetis.so \
           -DPARMETIS_INCLUDES=/usr/include -DPARMETIS_LIBRARIES=/usr/lib/libparmetis.so \
           -DWITH_SCALAPACK=1 -DSCALAPACKLIB=$LIB/libscalapack-openmpi.so -DWITH_ARPACK=0 \
           -DWITH_CGAL=ON -DWITH_CGAL_FILTERED_KERNEL=ON \
           -DWITH_GTE=ON -DGTE_INCLUDE_DIR=/src/GeometricTools/GTE -DWITH_TORCH=OFF \
    && cmake --build aero-f/build -j "$J" \
    # The tools. They declare an old CMake minimum, which CMake 4 refuses without the policy setting.
    && for t in sower metis gmsh2top cd2tet; do \
           cmake -S $t -B $t/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
           && cmake --build $t/build -j "$J" || exit 1; \
       done \
    # xp2exo uses Ubuntu's Exodus II library (libexoIIv2c).
    && cmake -S xp2exo -B xp2exo/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
           -DEXODUS_INCLUDE_DIR=/usr/include -DEXODUS_LIBRARIES=$LIB/libexoIIv2c.so \
           -DNetCDF_INCLUDE_DIR=/usr/include -DNetCDF_LIBRARIES=$LIB/libnetcdf.so \
    && cmake --build xp2exo/build -j "$J"

# Collect the programs, and list the Ubuntu packages that provide every library they load.
RUN mkdir -p /opt/frg/bin \
    && cp aero-f/build/bin/aerof.opt sower/build/bin/sower metis/build/bin/* xp2exo/build/bin/xp2exo \
          gmsh2top/build/bin/gmsh2top cd2tet/build/bin/cd2tet /opt/frg/bin/ \
    && strip /opt/frg/bin/* \
    && if ldd /opt/frg/bin/* | grep 'not found'; then echo "missing libraries" >&2; exit 1; fi \
    && ldd /opt/frg/bin/* | awk '/=>/ {print $3}' | sort -u | xargs readlink -f | sort -u \
       | while read -r lib; do \
             dpkg -S "$lib" 2>/dev/null || dpkg -S "${lib#/usr}" 2>/dev/null \
             || { echo "no package provides $lib" >&2; exit 1; }; \
         done | cut -d: -f1 | sort -u > /opt/frg/runtime-packages.txt \
    && echo "runtime packages: $(tr '\n' ' ' < /opt/frg/runtime-packages.txt)"

# ---------------------------------------------------------------------------------------------------------------------
FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive
COPY --from=build /opt/frg/runtime-packages.txt /tmp/
RUN apt-get update \
    && xargs -a /tmp/runtime-packages.txt apt-get install -y --no-install-recommends openmpi-bin \
    && rm -rf /var/lib/apt/lists/* /tmp/runtime-packages.txt

# A normal user, because Open MPI will not run as root. Ubuntu's image has a user "ubuntu" with ID 1000; this one takes
# its place, so on Linux the files it writes in a mounted folder belong to the usual first user (ID 1000).
RUN userdel --remove ubuntu && useradd --create-home --uid 1000 --shell /bin/bash aero
COPY --from=build /opt/frg/bin/ /home/aero/frg/bin/
COPY aero_env.sh /home/aero/frg/aero_env.sh
# Readable by any user ID (Ubuntu creates home folders as owner-only), for scripts/aerof.sh on Linux, which runs the
# container under the caller's own user ID.
RUN echo 'source ~/frg/aero_env.sh' >> /home/aero/.bashrc && chmod 755 /home/aero

USER aero
# HOME is set explicitly so ~/frg/aero_env.sh is found when the container runs under another user ID (docker --user).
ENV HOME=/home/aero FRG_HOME=/home/aero/frg PATH=/home/aero/frg/bin:$PATH OMP_NUM_THREADS=1
WORKDIR /work
CMD ["bash"]
