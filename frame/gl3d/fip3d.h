/* Headless EGL + OpenGL ES 3.0 Side-by-Side stereo 3D phone renderer over GBM DMA-BUF. */
#ifndef FIP3D_H
#define FIP3D_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FIP3D_NUM_SLOTS 3

typedef struct fip3d_ctx fip3d_ctx;

/* Create headless EGL/GLES3 context over GBM render node (e.g. "/dev/dri/renderD128")
 * with FIP3D_NUM_SLOTS triple-buffered linear ABGR8888 DMA-BUF targets of size (2*eye_w, eye_h). */
fip3d_ctx *fip3d_create(int eye_w, int eye_h, const char *render_node);

/* Destroy context and release all GL, EGL, GBM, and DRM resources. */
void fip3d_destroy(fip3d_ctx *ctx);

/* Query DMA-BUF export attributes for slot in [0, FIP3D_NUM_SLOTS).
 * Returns a newly duplicated dmabuf fd in *out_fd (caller owns and must close() it).
 * Returns 0 on success, -1 on error. */
int fip3d_get_slot_dmabuf(
    fip3d_ctx *ctx,
    int slot,
    int *out_fd,
    uint32_t *out_stride,
    uint32_t *out_offset,
    uint32_t *out_width,
    uint32_t *out_height,
    uint32_t *out_format);

/* Upload one static mesh part (VBO/IBO/VAO created once).
 * vertices: num_verts * 3 floats
 * normals:  num_verts * 3 floats
 * uvs:      num_verts * 2 floats
 * indices:  num_indices uint32
 * base_color_srgb: 4 floats (R, G, B, A) in [0, 1]
 * tex_rgba: optional static RGBA8 texture (NULL if none)
 * Returns part index >= 0 on success, -1 on error. */
int fip3d_add_part(
    fip3d_ctx *ctx,
    const float *vertices,
    const float *normals,
    const float *uvs,
    int num_verts,
    const uint32_t *indices,
    int num_indices,
    const float base_color_srgb[4],
    float metallic,
    float roughness,
    int is_screen,
    int is_blend,
    const uint8_t *tex_rgba,
    int tex_w,
    int tex_h);

/* Upload or update the live AirPlay display RGBA8 texture (row 0 = top of image).
 * Uses glTexSubImage2D when dimensions match previous upload. */
int fip3d_update_screen_texture(
    fip3d_ctx *ctx,
    const uint8_t *rgba,
    int width,
    int height);

/* Render one Side-by-Side stereo frame into the next triple-buffered DMA-BUF slot.
 * All 4x4 matrices are column-major float[16] (OpenGL convention).
 * screen_rot: 0 = portrait, 1 = landscape (+y up), 2 = landscape (-y up), 3 = upside down.
 * Returns rendered slot index in [0, FIP3D_NUM_SLOTS) on success, -1 on error. */
int fip3d_render_sbs(
    fip3d_ctx *ctx,
    const float model_col[16],
    const float left_view_col[16],
    const float left_proj_col[16],
    const float right_view_col[16],
    const float right_proj_col[16],
    const float left_eye_world[3],
    const float right_eye_world[3],
    int screen_rot);

/* Read back a rendered slot's RGBA8 image via gbm_bo_map into out_rgba (2*eye_w * eye_h * 4 bytes).
 * Useful for verification / preview PNG export. Returns 0 on success, -1 on error. */
int fip3d_readback_slot(fip3d_ctx *ctx, int slot, uint8_t *out_rgba);

/* Return last error message (thread-local / static buffer). */
const char *fip3d_last_error(void);

#ifdef __cplusplus
}
#endif

#endif /* FIP3D_H */
