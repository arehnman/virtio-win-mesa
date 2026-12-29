This directory has a Gallium state tracker for D3D10 UMD DDI.

It still uses TGSI, not not NIR.

Currently it only supports SW rasterizers.  See
src/gallium/targets/d3d10umd/README.md for further details.

### Experimental NV12 Texture2D path

Set `D3D10UMD_YTTRIUM_NV12=1` before starting a test process. This opt-in
path represents a local, even-sized D3D11 NV12 texture as two Gallium
resources. Create an R8_UNORM SRV for Y and an R8G8_UNORM SRV for UV.
Initial data and staging maps use one byte pitch for both planes, with
interleaved UV immediately after all Y rows. Use even coordinates and
extents for region transfers.

Only single-sample, single-mip, non-array Texture2D resources with shader
resource binding or no binding are handled. Shared handles, primary
surfaces, decoder bindings, P010 and video device callbacks are outside
this experiment. Leave the variable unset for the existing path.
