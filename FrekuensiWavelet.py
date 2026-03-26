#24343031_DEALEXA FATIKA DZIKRA_MINGGU 7
import cv2
import numpy as np
import matplotlib.pyplot as plt
import pywt
import time

# =========================================
# 1. LOAD IMAGE
# =========================================
img = cv2.imread('natural.jpg', cv2.IMREAD_GRAYSCALE)
# =========================================
# 2. BUAT NOISE PERIODIK
# =========================================
rows, cols = img.shape
x = np.arange(cols)
y = np.arange(rows)
X, Y = np.meshgrid(x, y)

noise = 50 * np.sin(2 * np.pi * X / 20)
img_periodic = img + noise
img_periodic = np.clip(img_periodic, 0, 255).astype(np.uint8)

# =========================================
# 3. FFT
# =========================================
def fft_process(image):
    f = np.fft.fft2(image)
    fshift = np.fft.fftshift(f)
    magnitude = np.log(1 + np.abs(fshift))
    phase = np.angle(fshift)
    return fshift, magnitude, phase

fshift, mag, phase = fft_process(img_periodic)

# =========================================
# 4. REKONSTRUKSI
# =========================================
def reconstruct(magnitude, phase):
    complex_img = np.exp(magnitude) * np.exp(1j * phase)
    img_back = np.fft.ifft2(np.fft.ifftshift(complex_img))
    return np.abs(img_back)

img_mag_only = reconstruct(mag, np.zeros_like(phase))
img_phase_only = reconstruct(np.ones_like(mag), phase)

# =========================================
# 5. FILTERING
# =========================================
def ideal_lowpass(shape, cutoff):
    rows, cols = shape
    crow, ccol = rows//2, cols//2
    mask = np.zeros((rows, cols))

    for i in range(rows):
        for j in range(cols):
            if np.sqrt((i-crow)**2 + (j-ccol)**2) <= cutoff:
                mask[i,j] = 1
    return mask

def gaussian_lowpass(shape, cutoff):
    rows, cols = shape
    crow, ccol = rows//2, cols//2
    x, y = np.meshgrid(np.arange(cols), np.arange(rows))
    d = (x-ccol)**2 + (y-crow)**2
    return np.exp(-d/(2*(cutoff**2)))

def apply_filter(fshift, mask):
    f_filtered = fshift * mask
    img_back = np.fft.ifft2(np.fft.ifftshift(f_filtered))
    return np.abs(img_back)

# Filter
lp_mask = ideal_lowpass(img.shape, 30)
gauss_mask = gaussian_lowpass(img.shape, 30)
hp_mask = 1 - lp_mask

img_lp = apply_filter(fshift, lp_mask)
img_gauss = apply_filter(fshift, gauss_mask)
img_hp = apply_filter(fshift, hp_mask)

# Notch filter
notch = np.ones_like(fshift)
notch[rows//2+10, cols//2+10] = 0
notch[rows//2-10, cols//2-10] = 0

img_notch = apply_filter(fshift, notch)

# =========================================
# 6. WAVELET
# =========================================
coeffs = pywt.dwt2(img, 'haar')
LL, (LH, HL, HH) = coeffs

# Rekonstruksi dari LL saja
coeffs_new = (LL, (np.zeros_like(LH), np.zeros_like(HL), np.zeros_like(HH)))
img_wavelet = pywt.idwt2(coeffs_new, 'haar')

# =========================================
# 7. METRIK
# =========================================
def mse(img1, img2):
    return np.mean((img1 - img2) ** 2)

def psnr(img1, img2):
    m = mse(img1, img2)
    if m == 0:
        return 100
    return 10 * np.log10((255**2) / m)

# =========================================
# 8. WAKTU KOMPUTASI
# =========================================
start = time.time()
_ = apply_filter(fshift, lp_mask)
end = time.time()

processing_time = end - start

# =========================================
# 9. PRINT METRIK
# =========================================
print("=== METRICS ===")
print("PSNR (LPF):", psnr(img, img_lp))
print("PSNR (Gaussian):", psnr(img, img_gauss))
print("PSNR (Notch):", psnr(img, img_notch))
print("Processing Time:", processing_time)

# =========================================
# 10. VISUALISASI
# =========================================
plt.figure(figsize=(15,10))

plt.subplot(3,4,1); plt.imshow(img,cmap='gray'); plt.title("Original")
plt.subplot(3,4,2); plt.imshow(img_periodic,cmap='gray'); plt.title("Periodic Noise")
plt.subplot(3,4,3); plt.imshow(mag,cmap='gray'); plt.title("Magnitude")
plt.subplot(3,4,4); plt.imshow(phase,cmap='gray'); plt.title("Phase")

plt.subplot(3,4,5); plt.imshow(img_lp,cmap='gray'); plt.title("Ideal LPF")
plt.subplot(3,4,6); plt.imshow(img_gauss,cmap='gray'); plt.title("Gaussian LPF")
plt.subplot(3,4,7); plt.imshow(img_hp,cmap='gray'); plt.title("Highpass")
plt.subplot(3,4,8); plt.imshow(img_notch,cmap='gray'); plt.title("Notch Filter")

plt.subplot(3,4,9); plt.imshow(img_mag_only,cmap='gray'); plt.title("Magnitude Only")
plt.subplot(3,4,10); plt.imshow(img_phase_only,cmap='gray'); plt.title("Phase Only")

plt.subplot(3,4,11); plt.imshow(LL,cmap='gray'); plt.title("Wavelet LL")
plt.subplot(3,4,12); plt.imshow(img_wavelet,cmap='gray'); plt.title("Wavelet Recon")

plt.tight_layout()
plt.show()

# =========================================
# 11. ANALISIS SEDERHANA
# =========================================
print("\n=== ANALISIS ===")
print("Lowpass -> Menghaluskan citra (menghilangkan detail)")
print("Highpass -> Menonjolkan tepi")
print("Notch -> Menghilangkan noise periodik")
print("Phase -> Menyimpan struktur citra")
print("Wavelet -> Memisahkan detail & struktur lokal")