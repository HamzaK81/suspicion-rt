#!/usr/bin/env bash
# Warn when WSL is short of memory before starting the demo. The runtime needs about
# 4 GB; with less, loading the models takes minutes instead of ~30 s.
avail_mb=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
if [ "$avail_mb" -lt 4000 ]; then
  echo "WARNING: only ${avail_mb} MB of memory is free in WSL; the demo needs about 4000 MB,"
  echo "so loading will be slow. The biggest memory users right now:"
  ps -eo rss=,args= --sort=-rss 2>/dev/null | head -5 | awk '{mb=int($1/1024); $1=""; printf "  %5d MB %s\n", mb, substr($0, 1, 100)}'
  echo "Stop them (other AI or GPU services) for a fast start."
  exit 1
fi
