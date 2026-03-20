# Quick Reference - Video Quality Settings

## Environment Variables

```bash
# Enable/disable quality enhancements (default: 1/enabled)
set ENHANCE_VIDEO_QUALITY=1

# Enable super-resolution upscaling (default: 0/disabled, experimental)
set USE_SUPER_RESOLUTION=0

# Use LivePortrait animation (default: 0/disabled)
set USE_LIVEPORTRAIT=0
```

## FFmpeg Quality Settings

### Streaming Chunks (Real-time)
```python
Preset: slow
CRF: 20
Profile: main
Audio: 160k AAC
x264: deblock=-2:-2:refs=4:me=hex:subq=7:trellis=2:8x8dct=1
```

### Full Videos (Non-streaming)
```python
Preset: slow
CRF: 19
Profile: high
Audio: 192k AAC
x264: deblock=-2:-2:refs=5:me=umh:subq=8:trellis=2:8x8dct=1
```

## CRF Quality Guide

| CRF | Quality | File Size | Use Case |
|-----|---------|-----------|----------|
| 16-18 | Very High | Large | Archival, master copies |
| 19-21 | High | Medium | **Current setting** - best for production |
| 22-25 | Good | Small | Web streaming, bandwidth limited |
| 26-28 | Acceptable | Very Small | Not recommended |

## Preset Speed/Quality Tradeoff

| Preset | Speed | Quality | CPU Usage |
|--------|-------|---------|-----------|
| ultrafast | Fastest | Lowest | ~10% |
| superfast | Very Fast | Low | ~20% |
| veryfast | Fast | Medium-Low | ~30% |
| faster | Moderate | Medium | ~40% |
| fast | Moderate | Medium | ~50% |
| medium | Moderate | Good | ~60% |
| **slow** | **Slower** | **Very Good** | **~75%** |
| slower | Slow | Excellent | ~85% |
| veryslow | Very Slow | Best | ~95% |
| placebo | Slowest | Marginally Better | 100% |

**Current**: `slow` - best balance for real-time streaming

## Frame Enhancement Pipeline

```
Rendered Frame
    ↓
LAB Color Space Conversion
    ↓
CLAHE (Contrast Enhancement)
    ↓
Unsharp Mask (Sharpening)
    ↓
Bilateral Filter (Noise Reduction)
    ↓
Enhanced Frame → FFmpeg Encoding
```

## Performance Monitoring

### Good Performance
```
[RenderTiming] frames=6 ... total=250-300ms
[MuxTiming] frames=6 ... total=300-400ms
```

### If Too Slow
1. Change preset: `slow` → `medium`
2. Increase CRF: `20` → `23`
3. Disable enhancements: `ENHANCE_VIDEO_QUALITY=0`

### If Quality Not Good Enough
1. Lower CRF: `20` → `18`
2. Use slower preset: `slow` → `slower`
3. Enable all enhancements (default)

## Common Issues

### Blocking Artifacts
- **Fix**: Lower CRF (18-20), ensure deblock filter is active

### Blurry Lips
- **Fix**: Ensure bilateral filter is used (not Gaussian)

### Flickering
- **Fix**: Temporal smoothing is enabled, check `_TEMPORAL_SMOOTH_ALPHA = 0.3`

### Encoding Too Slow
- **Fix**: Use `medium` preset instead of `slow`

### Audio/Video Sync Issues
- **Fix**: Check FPS matches between render and FFmpeg (currently 20 FPS)

## File Locations

- Main code: `lipsync_service.py`
- Quality docs: `QUALITY_SETTINGS.md`
- This guide: `QUALITY_QUICK_REFERENCE.md`

## Testing Commands

```bash
# Test with enhancements
python app.py

# Test without enhancements (faster)
set ENHANCE_VIDEO_QUALITY=0
python app.py

# Monitor logs
python app.py 2>&1 | Select-String "RenderTiming|MuxTiming"
```
