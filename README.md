# Photo Enhancer using Real-ESRGAN

## Overview

This project uses **Real-ESRGAN** to enhance low-resolution or blurry images into high-quality images.  
Users can upload an image and select one of five pre-trained models for enhancement. The API shows **both input and output images** for direct comparison.

## Features

- Supports multiple pre-trained models:
  - RealESRGAN_x4plus
  - RealESRNet_x4plus
  - RealESRGAN_x4plus_anime_6B
  - RealESRGAN_x2plus
  - realesr-general-x4v3
- Fast and efficient image enhancement using GPU acceleration.
- Swagger UI allows uploading images and selecting the enhancement model from a dropdown.
- Saves enhanced images locally in the `results` folder.
- Streaming response in Swagger to preview output image without downloading.
- Built with **FastAPI**, **OpenCV**, and **PyTorch**.

## Installation

Clone the repository and enter its folder:

```bash
git clone https://github.com/abdul123-haseeb/Photo-Enhancer-using-RealESRGAN-.git
cd Photo-Enhancer-using-RealESRGAN-
