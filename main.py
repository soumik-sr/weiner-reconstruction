import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
 
# load blurred image and PSF (same steps as Deconv_example.ipynb)
img = pd.read_csv('autoexposed_img.csv').to_numpy()
img = img[0:255, 0:255]
 
h = pd.read_csv('PSF_padded.csv').to_numpy()
h = h[0:255, 0:255]
h = np.roll(h, -1, axis=1)
h = h / np.sum(h[:])
 
M = img.shape[0]
 
Gout = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(img)))
H = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(h)))
 
def wiener_deconvolve(Gout, H, inv_snr):
    W = np.conj(H) / (np.abs(H)**2 + inv_snr)
    G_est = W * Gout
    g_est = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(G_est)))
    return np.real(g_est)
 
inv_snr_values = [10, 1, 0.1, 0.01, 0.001, 0.0001]
results = {}
for inv_snr in inv_snr_values:
    results[inv_snr] = wiener_deconvolve(Gout, H, inv_snr)
 
# print min/max/mean/std for each 1/SNR to see how output range grows
print("1/SNR   min      max      mean     std")
for inv_snr in inv_snr_values:
    r = results[inv_snr]
    print(inv_snr, r.min(), r.max(), r.mean(), r.std())
 
# plot all results on the same 0-255 scale
fig, axes = plt.subplots(2, 4, figsize=(18, 9))
 
axes[0,0].imshow(img, cmap='gray')
axes[0,0].set_title('Blurred/noisy image\n$g_{out}(x,y)$')
axes[0,0].axis('off')
 
axes[0,1].imshow(h, cmap='gray')
axes[0,1].set_title('PSF  $h(x,y)$')
axes[0,1].axis('off')
 
axes_flat = axes.flatten()[2:]
for ax, inv_snr in zip(axes_flat, inv_snr_values):
    ax.imshow(results[inv_snr], cmap='gray', vmin=0, vmax=255)
    ax.set_title(f'Wiener recovery\n1/SNR = {inv_snr:g}')
    ax.axis('off')
 
plt.suptitle('Wiener deconvolution results (common display scale: 0-255)')
plt.tight_layout()
plt.savefig('wiener_results_common_scale.png', dpi=150)
plt.close()
 
# same results but with 1-99 percentile contrast so low 1/SNR cases are visible too
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
for ax, inv_snr in zip(axes.flatten(), inv_snr_values):
    r = results[inv_snr]
    vmin, vmax = np.percentile(r, [1, 99])
    ax.imshow(r, cmap='gray', vmin=vmin, vmax=vmax)
    ax.set_title(f'1/SNR = {inv_snr:g}')
    ax.axis('off')
plt.suptitle('Wiener deconvolution results (1-99 percentile contrast)')
plt.tight_layout()
plt.savefig('wiener_results_percentile_scale.png', dpi=150)
plt.close()
 
