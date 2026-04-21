package com.traffic.preprocessing;

import org.bytedeco.opencv.global.opencv_core;
import org.bytedeco.opencv.global.opencv_imgproc;
import org.bytedeco.opencv.global.opencv_imgcodecs;
import org.bytedeco.opencv.opencv_core.Mat;
import org.bytedeco.opencv.opencv_core.Point;
import org.bytedeco.opencv.opencv_core.Size;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * 图像增强类
 * 提供多种数据增强技术，用于增加训练数据多样性，防止过拟合
 */
public class ImageAugmenter {
    private static final Logger logger = LoggerFactory.getLogger(ImageAugmenter.class);
    
    private final Random random;
    private final ImagePreprocessor preprocessor;
    
    // 增强参数
    private double rotationRange;    // 旋转范围（角度）
    private double widthShiftRange;  // 宽度平移范围（比例）
    private double heightShiftRange; // 高度平移范围（比例）
    private double zoomRange;        // 缩放范围
    private double brightnessRange;  // 亮度变化范围
    private boolean horizontalFlip;  // 是否水平翻转
    private boolean verticalFlip;    // 是否垂直翻转
    private double noiseLevel;       // 噪声水平
    
    /**
     * 构造函数
     */
    public ImageAugmenter(ImagePreprocessor preprocessor) {
        this.random = new Random();
        this.preprocessor = preprocessor;
        
        // 默认增强参数
        this.rotationRange = 15.0;
        this.widthShiftRange = 0.1;
        this.heightShiftRange = 0.1;
        this.zoomRange = 0.1;
        this.brightnessRange = 0.2;
        this.horizontalFlip = false;
        this.verticalFlip = false;
        this.noiseLevel = 0.05;
    }
    
    /**
     * 对单张图像进行增强
     * @param imagePath 原始图像路径
     * @param augmentCount 增强次数
     * @return 增强后的INDArray列表
     */
    public List<INDArray> augment(String imagePath, int augmentCount) {
        List<INDArray> augmentedImages = new ArrayList<>();
        
        try {
            // 读取原始图像
            Mat original = opencv_imgcodecs.imread(imagePath);
            if (original.empty()) {
                logger.error("无法读取图像进行增强: {}", imagePath);
                return augmentedImages;
            }
            
            // 生成增强图像
            for (int i = 0; i < augmentCount; i++) {
                Mat augmented = applyRandomAugmentation(original.clone());
                
                // 预处理增强后的图像
                INDArray array = preprocessAugmented(augmented);
                augmentedImages.add(array);
                
                augmented.release();
            }
            
            original.release();
            logger.debug("图像增强完成: {} -> {} 张", imagePath, augmentCount);
            
        } catch (Exception e) {
            logger.error("图像增强失败: {}", imagePath, e);
        }
        
        return augmentedImages;
    }
    
    /**
     * 应用随机增强
     */
    private Mat applyRandomAugmentation(Mat image) {
        Mat augmented = image;
        
        // 随机旋转
        if (rotationRange > 0) {
            double angle = random.nextDouble() * 2 * rotationRange - rotationRange;
            augmented = rotate(augmented, angle);
        }
        
        // 随机平移
        if (widthShiftRange > 0 || heightShiftRange > 0) {
            double dx = random.nextDouble() * 2 * widthShiftRange - widthShiftRange;
            double dy = random.nextDouble() * 2 * heightShiftRange - heightShiftRange;
            augmented = translate(augmented, dx, dy);
        }
        
        // 随机缩放
        if (zoomRange > 0) {
            double zoom = 1 + (random.nextDouble() * 2 * zoomRange - zoomRange);
            augmented = zoom(augmented, zoom);
        }
        
        // 随机亮度变化
        if (brightnessRange > 0) {
            double brightness = random.nextDouble() * 2 * brightnessRange - brightnessRange;
            augmented = adjustBrightness(augmented, brightness);
        }
        
        // 随机水平翻转
        if (horizontalFlip && random.nextBoolean()) {
            augmented = flipHorizontal(augmented);
        }
        
        // 随机垂直翻转
        if (verticalFlip && random.nextBoolean()) {
            augmented = flipVertical(augmented);
        }
        
        // 随机添加噪声
        if (noiseLevel > 0) {
            augmented = addNoise(augmented, noiseLevel);
        }
        
        return augmented;
    }
    
    /**
     * 旋转图像
     */
    private Mat rotate(Mat image, double angle) {
        Mat rotated = new Mat();
        Point center = new Point(image.cols() / 2, image.rows() / 2);
        Mat rotationMatrix = opencv_imgproc.getRotationMatrix2D(center, angle, 1.0);
        
        opencv_imgproc.warpAffine(image, rotated, rotationMatrix, image.size(),
            opencv_imgproc.INTER_LINEAR, opencv_core.BORDER_CONSTANT,
            opencv_core.Scalar.all(0));
        
        rotationMatrix.release();
        return rotated;
    }
    
    /**
     * 平移图像
     */
    private Mat translate(Mat image, double dx, double dy) {
        Mat translated = new Mat();
        int xShift = (int) (dx * image.cols());
        int yShift = (int) (dy * image.rows());
        
        Mat translationMatrix = opencv_core.Mat.eye(2, 3, opencv_core.CV_64F).asMat();
        translationMatrix.put(0, 2, xShift);
        translationMatrix.put(1, 2, yShift);
        
        opencv_imgproc.warpAffine(image, translated, translationMatrix, image.size(),
            opencv_imgproc.INTER_LINEAR, opencv_core.BORDER_CONSTANT,
            opencv_core.Scalar.all(0));
        
        translationMatrix.release();
        return translated;
    }
    
    /**
     * 缩放图像
     */
    private Mat zoom(Mat image, double zoomFactor) {
        Mat zoomed = new Mat();
        
        int newWidth = (int) (image.cols() * zoomFactor);
        int newHeight = (int) (image.rows() * zoomFactor);
        
        // 缩放
        Mat resized = new Mat();
        opencv_imgproc.resize(image, resized, new Size(newWidth, newHeight));
        
        // 裁剪或填充到原始大小
        if (zoomFactor > 1.0) {
            // 裁剪中心区域
            int x = (newWidth - image.cols()) / 2;
            int y = (newHeight - image.rows()) / 2;
            if (x >= 0 && y >= 0 && x + image.cols() <= newWidth && y + image.rows() <= newHeight) {
                opencv_imgproc.getRectSubPix(resized, image.size(),
                    new Point(x + image.cols() / 2.0, y + image.rows() / 2.0), zoomed);
            } else {
                zoomed = resized.clone();
            }
        } else {
            // 填充
            int xPad = (image.cols() - newWidth) / 2;
            int yPad = (image.rows() - newHeight) / 2;
            opencv_core.copyMakeBorder(resized, zoomed, yPad, yPad, xPad, xPad,
                opencv_core.BORDER_CONSTANT, opencv_core.Scalar.all(0));
        }
        
        resized.release();
        return zoomed;
    }
    
    /**
     * 调整亮度
     */
    private Mat adjustBrightness(Mat image, double brightnessFactor) {
        Mat adjusted = new Mat();
        double alpha = 1.0;
        double beta = brightnessFactor * 255;
        
        image.convertTo(adjusted, -1, alpha, beta);
        return adjusted;
    }
    
    /**
     * 水平翻转
     */
    private Mat flipHorizontal(Mat image) {
        Mat flipped = new Mat();
        opencv_core.flip(image, flipped, 1);
        return flipped;
    }
    
    /**
     * 垂直翻转
     */
    private Mat flipVertical(Mat image) {
        Mat flipped = new Mat();
        opencv_core.flip(image, flipped, 0);
        return flipped;
    }
    
    /**
     * 添加噪声
     */
    private Mat addNoise(Mat image, double noiseLevel) {
        Mat noisy = new Mat();
        image.copyTo(noisy);
        
        // 添加高斯噪声
        Mat noise = new Mat(image.size(), image.type());
        opencv_core.randn(noise, opencv_core.Scalar.all(0),
            opencv_core.Scalar.all(noiseLevel * 255));
        
        opencv_core.add(noisy, noise, noisy);
        noise.release();
        
        return noisy;
    }
    
    /**
     * 预处理增强后的图像
     */
    private INDArray preprocessAugmented(Mat image) {
        // 调整大小
        Mat resized = new Mat();
        opencv_imgproc.resize(image, resized,
            new Size(preprocessor.getTargetWidth(), preprocessor.getTargetHeight()));
        
        // 转换颜色空间
        if (preprocessor.isGrayscale() && resized.channels() == 3) {
            Mat gray = new Mat();
            opencv_imgproc.cvtColor(resized, gray, opencv_imgproc.COLOR_BGR2GRAY);
            resized.release();
            resized = gray;
        }
        
        // 转换为INDArray
        int channels = resized.channels();
        int height = resized.rows();
        int width = resized.cols();
        
        byte[] data = new byte[(int) resized.total() * channels];
        resized.data().get(data);
        
        INDArray array = org.nd4j.linalg.factory.Nd4j.create(channels, height, width);
        
        for (int c = 0; c < channels; c++) {
            for (int h = 0; h < height; h++) {
                for (int w = 0; w < width; w++) {
                    int index = (h * width + w) * channels + (channels == 1 ? 0 : (2 - c));
                    float value = (data[index] & 0xFF);
                    array.putScalar(new int[]{c, h, w}, value);
                }
            }
        }
        
        // 归一化
        if (preprocessor.isNormalize()) {
            array = array.div(255.0);
        }
        
        resized.release();
        return array;
    }
    
    // Setters for augmentation parameters
    public void setRotationRange(double rotationRange) { this.rotationRange = rotationRange; }
    public void setWidthShiftRange(double widthShiftRange) { this.widthShiftRange = widthShiftRange; }
    public void setHeightShiftRange(double heightShiftRange) { this.heightShiftRange = heightShiftRange; }
    public void setZoomRange(double zoomRange) { this.zoomRange = zoomRange; }
    public void setBrightnessRange(double brightnessRange) { this.brightnessRange = brightnessRange; }
    public void setHorizontalFlip(boolean horizontalFlip) { this.horizontalFlip = horizontalFlip; }
    public void setVerticalFlip(boolean verticalFlip) { this.verticalFlip = verticalFlip; }
    public void setNoiseLevel(double noiseLevel) { this.noiseLevel = noiseLevel; }
    
    // Getters
    public double getRotationRange() { return rotationRange; }
    public double getWidthShiftRange() { return widthShiftRange; }
    public double getHeightShiftRange() { return heightShiftRange; }
    public double getZoomRange() { return zoomRange; }
    public double getBrightnessRange() { return brightnessRange; }
    public boolean isHorizontalFlip() { return horizontalFlip; }
    public boolean isVerticalFlip() { return verticalFlip; }
    public double getNoiseLevel() { return noiseLevel; }
}
