package com.traffic.data;

import com.traffic.preprocessing.ImagePreprocessor;
import com.traffic.preprocessing.ImageAugmenter;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.DataSet;
import org.nd4j.linalg.factory.Nd4j;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;

/**
 * 数据集加载器
 * 负责加载、组织和准备训练/测试数据集
 */
public class DatasetLoader {
    private static final Logger logger = LoggerFactory.getLogger(DatasetLoader.class);
    
    // 支持的图像扩展名
    private static final String[] SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"};
    
    private final ImagePreprocessor preprocessor;
    private final ImageAugmenter augmenter;
    private final Map<String, Integer> classMapping;
    private final int numClasses;
    
    /**
     * 构造函数
     */
    public DatasetLoader(ImagePreprocessor preprocessor, int numClasses) {
        this.preprocessor = preprocessor;
        this.augmenter = new ImageAugmenter(preprocessor);
        this.numClasses = numClasses;
        this.classMapping = new HashMap<>();
    }
    
    /**
     * 加载数据集
     * @param dataDir 数据目录（按类别子目录组织）
     * @param trainRatio 训练集比例
     * @return 包含训练集和测试集的Map
     */
    public Map<String, DataSet> loadDataset(String dataDir, double trainRatio) throws IOException {
        logger.info("开始加载数据集: {}", dataDir);
        
        // 加载所有图像路径和标签
        List<LabeledImage> labeledImages = loadLabeledImages(dataDir);
        
        if (labeledImages.isEmpty()) {
            throw new IOException("没有找到任何图像数据");
        }
        
        // 打乱数据
        Collections.shuffle(labeledImages, new Random(System.currentTimeMillis()));
        
        // 划分训练集和测试集
        int trainSize = (int) (labeledImages.size() * trainRatio);
        List<LabeledImage> trainData = labeledImages.subList(0, trainSize);
        List<LabeledImage> testData = labeledImages.subList(trainSize, labeledImages.size());
        
        logger.info("数据集划分: 训练集 {} 张, 测试集 {} 张", trainData.size(), testData.size());
        
        // 转换为DataSet
        DataSet trainDataset = createDataset(trainData, false);
        DataSet testDataset = createDataset(testData, false);
        
        Map<String, DataSet> result = new HashMap<>();
        result.put("train", trainDataset);
        result.put("test", testDataset);
        
        logger.info("数据集加载完成");
        return result;
    }
    
    /**
     * 加载带增强的训练集
     * @param dataDir 数据目录
     * @param trainRatio 训练集比例
     * @param augmentCount 每张图像增强数量
     * @return 包含训练集和测试集的Map
     */
    public Map<String, DataSet> loadDatasetWithAugmentation(String dataDir, double trainRatio, int augmentCount) throws IOException {
        logger.info("开始加载带增强的数据集: {}", dataDir);
        
        // 加载所有图像路径和标签
        List<LabeledImage> labeledImages = loadLabeledImages(dataDir);
        
        if (labeledImages.isEmpty()) {
            throw new IOException("没有找到任何图像数据");
        }
        
        // 打乱数据
        Collections.shuffle(labeledImages, new Random(System.currentTimeMillis()));
        
        // 划分训练集和测试集
        int trainSize = (int) (labeledImages.size() * trainRatio);
        List<LabeledImage> trainData = labeledImages.subList(0, trainSize);
        List<LabeledImage> testData = labeledImages.subList(trainSize, labeledImages.size());
        
        logger.info("数据集划分: 训练集 {} 张, 测试集 {} 张", trainData.size(), testData.size());
        
        // 转换为DataSet（训练集带增强）
        DataSet trainDataset = createDatasetWithAugmentation(trainData, augmentCount);
        DataSet testDataset = createDataset(testData, false);
        
        Map<String, DataSet> result = new HashMap<>();
        result.put("train", trainDataset);
        result.put("test", testDataset);
        
        logger.info("带增强数据集加载完成，训练集扩增至 {} 张", trainDataset.numExamples());
        return result;
    }
    
    /**
     * 加载带标签的图像路径
     */
    private List<LabeledImage> loadLabeledImages(String dataDir) throws IOException {
        List<LabeledImage> labeledImages = new ArrayList<>();
        File dir = new File(dataDir);
        
        if (!dir.exists() || !dir.isDirectory()) {
            throw new IOException("数据目录不存在: " + dataDir);
        }
        
        // 遍历类别子目录
        File[] classDirs = dir.listFiles(File::isDirectory);
        if (classDirs == null || classDirs.length == 0) {
            throw new IOException("数据目录下没有类别子目录");
        }
        
        // 建立类别映射
        int classIndex = 0;
        for (File classDir : classDirs) {
            String className = classDir.getName();
            if (!classMapping.containsKey(className)) {
                classMapping.put(className, classIndex);
                classIndex++;
            }
            
            // 加载该类别下的所有图像
            List<String> imagePaths = loadImagePaths(classDir.getAbsolutePath());
            for (String path : imagePaths) {
                labeledImages.add(new LabeledImage(path, classMapping.get(className)));
            }
            
            logger.info("类别 {}: {} 张图像", className, imagePaths.size());
        }
        
        return labeledImages;
    }
    
    /**
     * 加载目录下的所有图像路径
     * 不仅检查扩展名，还验证实际的图像格式有效性
     */
    private List<String> loadImagePaths(String dirPath) {
        List<String> imagePaths = new ArrayList<>();
        File dir = new File(dirPath);
        
        if (!dir.exists() || !dir.isDirectory()) {
            return imagePaths;
        }
        
        // 第一步：按扩展名过滤
        File[] files = dir.listFiles((d, name) -> {
            String lowerName = name.toLowerCase();
            for (String ext : SUPPORTED_IMAGE_EXTENSIONS) {
                if (lowerName.endsWith(ext)) {
                    return true;
                }
            }
            return false;
        });
        
        if (files != null) {
            // 第二步：验证实际的图像有效性
            int skippedCount = 0;
            for (File file : files) {
                String filePath = file.getAbsolutePath();
                // 使用 ImagePreprocessor 验证图像是否有效
                if (preprocessor.isValidImage(filePath)) {
                    imagePaths.add(filePath);
                } else {
                    skippedCount++;
                    logger.warn("跳过无效图像文件: {}", filePath);
                }
            }
            
            if (skippedCount > 0) {
                logger.info("目录 {} 中跳过 {} 张无效图像", dirPath, skippedCount);
            }
        }
        
        return imagePaths;
    }
    
    /**
     * 创建DataSet
     */
    private DataSet createDataset(List<LabeledImage> labeledImages, boolean shuffle) {
        if (labeledImages.isEmpty()) {
            return null;
        }
        
        List<INDArray> features = new ArrayList<>();
        List<INDArray> labels = new ArrayList<>();
        
        for (LabeledImage item : labeledImages) {
            try {
                INDArray feature = preprocessor.preprocess(item.getImagePath());
                features.add(feature);
                
                // 创建one-hot编码标签
                INDArray label = Nd4j.create(numClasses);
                label.putScalar(item.getLabel(), 1.0);
                labels.add(label);
            } catch (IOException e) {
                logger.error("加载图像失败: {}", item.getImagePath(), e);
            }
        }
        
        if (features.isEmpty()) {
            throw new RuntimeException("没有成功加载任何图像");
        }
        
        // 转换为批量INDArray
        int batchSize = features.size();
        INDArray featuresArray = Nd4j.create(batchSize, features.get(0).shape());
        INDArray labelsArray = Nd4j.create(batchSize, numClasses);
        
        for (int i = 0; i < batchSize; i++) {
            featuresArray.putRow(i, features.get(i));
            labelsArray.putRow(i, labels.get(i));
        }
        
        return new DataSet(featuresArray, labelsArray);
    }
    
    /**
     * 创建带增强的DataSet
     */
    private DataSet createDatasetWithAugmentation(List<LabeledImage> labeledImages, int augmentCount) {
        if (labeledImages.isEmpty()) {
            return null;
        }
        
        List<INDArray> features = new ArrayList<>();
        List<INDArray> labels = new ArrayList<>();
        
        for (LabeledImage item : labeledImages) {
            try {
                // 添加原始图像
                INDArray original = preprocessor.preprocess(item.getImagePath());
                features.add(original);
                
                // 创建one-hot编码标签
                INDArray label = Nd4j.create(numClasses);
                label.putScalar(item.getLabel(), 1.0);
                labels.add(label);
                
                // 添加增强图像
                List<INDArray> augmented = augmenter.augment(item.getImagePath(), augmentCount);
                for (INDArray aug : augmented) {
                    features.add(aug);
                    labels.add(label.dup());
                }
            } catch (IOException e) {
                logger.error("加载图像失败: {}", item.getImagePath(), e);
            }
        }
        
        if (features.isEmpty()) {
            throw new RuntimeException("没有成功加载任何图像");
        }
        
        // 转换为批量INDArray
        int batchSize = features.size();
        INDArray featuresArray = Nd4j.create(batchSize, features.get(0).shape());
        INDArray labelsArray = Nd4j.create(batchSize, numClasses);
        
        // 打乱数据
        List<Integer> indices = new ArrayList<>();
        for (int i = 0; i < batchSize; i++) {
            indices.add(i);
        }
        Collections.shuffle(indices);
        
        for (int i = 0; i < batchSize; i++) {
            int idx = indices.get(i);
            featuresArray.putRow(i, features.get(idx));
            labelsArray.putRow(i, labels.get(idx));
        }
        
        return new DataSet(featuresArray, labelsArray);
    }
    
    /**
     * 获取类别映射
     */
    public Map<String, Integer> getClassMapping() {
        return new HashMap<>(classMapping);
    }
    
    /**
     * 获取类别数量
     */
    public int getNumClasses() {
        return numClasses;
    }
    
    /**
     * 获取增强器
     */
    public ImageAugmenter getAugmenter() {
        return augmenter;
    }
    
    /**
     * 内部类：带标签的图像
     */
    private static class LabeledImage {
        private final String imagePath;
        private final int label;
        
        public LabeledImage(String imagePath, int label) {
            this.imagePath = imagePath;
            this.label = label;
        }
        
        public String getImagePath() { return imagePath; }
        public int getLabel() { return label; }
    }
}
