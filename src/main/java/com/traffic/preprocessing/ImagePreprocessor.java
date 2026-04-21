package com.traffic.preprocessing;

import org.bytedeco.opencv.global.opencv_imgcodecs;
import org.bytedeco.opencv.global.opencv_imgproc;
import org.bytedeco.opencv.opencv_core.Mat;
import org.bytedeco.opencv.opencv_core.Size;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * 图像预处理类
 * 负责图像的清洗、归一化和基本处理
 */
public class ImagePreprocessor {
    private static final Logger logger = LoggerFactory.getLogger(ImagePreprocessor.class);
    
    // 支持的图像扩展名（用于文件过滤）
    private static final String[] SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"};
    
    // 图像扩展名正则表达式模式
    private static final String IMAGE_EXTENSION_PATTERN = ".*\\.(jpg|jpeg|png|bmp)$";
    
    private final int targetWidth;
    private final int targetHeight;
    private final boolean normalize;
    private final boolean grayscale;
    
    /**
     * 构造函数
     * @param targetWidth 目标宽度
     * @param targetHeight 目标高度
     * @param normalize 是否归一化
     * @param grayscale 是否转为灰度图
     */
    public ImagePreprocessor(int targetWidth, int targetHeight, boolean normalize, boolean grayscale) {
        this.targetWidth = targetWidth;
        this.targetHeight = targetHeight;
        this.normalize = normalize;
        this.grayscale = grayscale;
    }
    
    /**
     * 预处理单张图像
     * @param imagePath 图像路径
     * @return 处理后的INDArray
     * @throws IOException 读取图像失败
     */
    public INDArray preprocess(String imagePath) throws IOException {
        logger.debug("预处理图像: {}", imagePath);
        
        // 读取图像
        Mat image = opencv_imgcodecs.imread(imagePath);
        if (image.empty()) {
            throw new IOException("无法读取图像: " + imagePath);
        }
        
        // 清洗图像（去噪）
        image = cleanImage(image);
        
        // 调整大小
        image = resizeImage(image);
        
        // 转换颜色空间
        if (grayscale) {
            image = toGrayscale(image);
        }
        
        // 转换为INDArray
        INDArray array = matToINDArray(image);
        
        // 归一化
        if (normalize) {
            array = normalizeImage(array);
        }
        
        // 释放内存
        image.release();
        
        return array;
    }
    
    /**
     * 批量预处理图像
     * @param imagePaths 图像路径列表
     * @return 处理后的INDArray列表
     */
    public List<INDArray> preprocessBatch(List<String> imagePaths) {
        List<INDArray> results = new ArrayList<>();
        
        for (String path : imagePaths) {
            try {
                results.add(preprocess(path));
            } catch (IOException e) {
                logger.error("预处理图像失败: {}", path, e);
            }
        }
        
        return results;
    }
    
    /**
     * 清洗图像（去噪）
     */
    private Mat cleanImage(Mat image) {
        Mat cleaned = new Mat();
        // 使用高斯滤波去噪
        opencv_imgproc.GaussianBlur(image, cleaned, new Size(3, 3), 0);
        return cleaned;
    }
    
    /**
     * 调整图像大小
     */
    private Mat resizeImage(Mat image) {
        Mat resized = new Mat();
        opencv_imgproc.resize(image, resized, new Size(targetWidth, targetHeight));
        return resized;
    }
    
    /**
     * 转换为灰度图
     */
    private Mat toGrayscale(Mat image) {
        Mat gray = new Mat();
        if (image.channels() == 3) {
            opencv_imgproc.cvtColor(image, gray, opencv_imgproc.COLOR_BGR2GRAY);
        } else {
            gray = image.clone();
        }
        return gray;
    }
    
    /**
     * 将Mat转换为INDArray
     */
    private INDArray matToINDArray(Mat image) {
        int channels = image.channels();
        int height = image.rows();
        int width = image.cols();
        
        // 获取图像数据
        byte[] data = new byte[(int) image.total() * channels];
        image.data().get(data);
        
        // 创建INDArray (CHW格式: channels, height, width)
        INDArray array = Nd4j.create(channels, height, width);
        
        for (int c = 0; c < channels; c++) {
            for (int h = 0; h < height; h++) {
                for (int w = 0; w < width; w++) {
                    int index = (h * width + w) * channels + (channels == 1 ? 0 : (2 - c)); // BGR to RGB
                    float value = (data[index] & 0xFF);
                    array.putScalar(new int[]{c, h, w}, value);
                }
            }
        }
        
        return array;
    }
    
    /**
     * 归一化图像到[0, 1]范围
     */
    private INDArray normalizeImage(INDArray image) {
        return image.div(255.0);
    }
    
    /**
     * 验证图像是否有效
     */
    public boolean isValidImage(String imagePath) {
        try {
            Mat image = opencv_imgcodecs.imread(imagePath);
            boolean valid = !image.empty();
            image.release();
            return valid;
        } catch (Exception e) {
            return false;
        }
    }
    
    /**
     * 清理数据目录中的无效图像
     */
    public int cleanDataset(String dataDir) throws IOException {
        Path dirPath = new File(dataDir).toPath();
        int removedCount = 0;
        
        List<Path> imagePaths = Files.walk(dirPath)
            .filter(Files::isRegularFile)
            .filter(p -> p.toString().toLowerCase().matches(IMAGE_EXTENSION_PATTERN))
            .toList();
        
        for (Path path : imagePaths) {
            if (!isValidImage(path.toString())) {
                Files.delete(path);
                removedCount++;
                logger.warn("删除无效图像: {}", path);
            }
        }
        
        logger.info("数据清洗完成，删除 {} 张无效图像", removedCount);
        return removedCount;
    }
    
    // Getters
    public int getTargetWidth() { return targetWidth; }
    public int getTargetHeight() { return targetHeight; }
    public boolean isNormalize() { return normalize; }
    public boolean isGrayscale() { return grayscale; }
}
