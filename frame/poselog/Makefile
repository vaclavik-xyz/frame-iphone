# Build on the Frame, in a container with g++ (e.g. Frametop's: scripts/in-box make).
# openvr.h comes from Valve's OpenVR at a pinned tag, checked by SHA-256.
OPENVR_TAG    ?= v2.15.6
OPENVR_SHA256 ?= 1e6ed57199896cc1f7c5484e50fa18955e97be15be690beb28d998c877ead7fd
# SteamVR's own client library (the host's /opt is at /run/host/opt in a distrobox).
OPENVR_LIBDIR ?= $(firstword $(wildcard /opt/steamvr/bin/linuxarm64 /run/host/opt/steamvr/bin/linuxarm64))

BUILD := build

$(BUILD)/fip-poselog: fip-poselog.cpp $(BUILD)/include/openvr.h
	$(CXX) -O2 -Wall -Wextra -std=c++17 -I$(BUILD)/include -o $@ $< \
	  -L$(OPENVR_LIBDIR) -lopenvr_api -Wl,-rpath,$(OPENVR_LIBDIR)

$(BUILD)/include/openvr.h:
	mkdir -p $(BUILD)/include
	curl -fsSL -o $@.tmp https://raw.githubusercontent.com/ValveSoftware/openvr/$(OPENVR_TAG)/headers/openvr.h
	echo "$(OPENVR_SHA256)  $@.tmp" | sha256sum -c -
	mv $@.tmp $@

clean:
	rm -rf $(BUILD)

.PHONY: clean
