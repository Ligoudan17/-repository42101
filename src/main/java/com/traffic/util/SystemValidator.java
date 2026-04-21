package com.traffic.util;

import com.traffic.preprocessing.ImagePreprocessor;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;

/**
 * 系统验证工具
 * 用于验证系统配置、环境和数据准备情况
 */
public class SystemValidator {
    private static final Logger logger = LoggerFactory.getLogger(SystemValidator.class);
    
    // 分隔线长度
    private static final int SEPARATOR_LENGTH = 60;
    private static final String SEPARATOR = StringUtil.repeat("=", SEPARATOR_LENGTH);
    
    // 内存阈值常量 (MB)
    private static final long MEMORY_THRESHOLD_GOOD = 4096;    // 4GB
    private static final long MEMORY_THRESHOLD_MIN = 2048;     // 2GB
    
    // CPU核心数阈值
    private static final int CPU_THRESHOLD_GOOD = 4;
    
    // 图像数量阈值
    private static final int MIN_IMAGES_PER_CLASS = 10;
    
    // 数据不平衡阈值
    private static final double IMBALANCE_RATIO_SEVERE = 10.0;
    private static final double IMBALANCE_RATIO_MODERATE = 5.0;
    
    // Java版本要求
    private static final int JAVA_VERSION_RECOMMENDED = 11;
    private static final int JAVA_VERSION_MIN = 8;
    
    // 内存单位转换
    private static final long MB = 1024 * 1024;
    
    // 支持的图像扩展名
    private static final String[] SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"};
    
    /**
     * 验证系统环境
     */
    public static ValidationResult validateEnvironment() {
        logger.info(SEPARATOR);
        logger.info("系统环境验证");
        logger.info(SEPARATOR);
        
        ValidationResult result = new ValidationResult();
        
        // 1. 检查Java版本
        logger.info("[1/5] 检查Java版本...");
        String javaVersion = System.getProperty("java.version");
        logger.info("Java版本: {}", javaVersion);
        
        int parsedVersion = StringUtil.parseJavaVersion(javaVersion);
        
        if (parsedVersion >= 0) {
            if (parsedVersion >= JAVA_VERSION_RECOMMENDED) {
                result.addPass("Java版本: " + javaVersion + " (符合推荐要求)");
            } else if (parsedVersion >= JAVA_VERSION_MIN) {
                result.addWarning("Java版本: " + javaVersion + " (最低要求满足，建议使用Java " + JAVA_VERSION_RECOMMENDED + "+)");
            } else {
                result.addError("Java版本: " + javaVersion + " (需要Java " + JAVA_VERSION_MIN + "+)");
            }
        } else {
            result.addWarning("无法确定Java版本: " + javaVersion);
        }
        
        // 2. 检查可用内存
        logger.info("[2/5] 检查可用内存...");
        Runtime runtime = Runtime.getRuntime();
        long maxMemory = runtime.maxMemory() / MB;
        long totalMemory = runtime.totalMemory() / MB;
        long freeMemory = runtime.freeMemory() / MB;
        
        logger.info("最大可用内存: {} MB", maxMemory);
        logger.info("已分配内存: {} MB", totalMemory);
        logger.info("空闲内存: {} MB", freeMemory);
        
        if (maxMemory >= MEMORY_THRESHOLD_GOOD) {
            result.addPass("可用内存充足: " + maxMemory + " MB");
        } else if (maxMemory >= MEMORY_THRESHOLD_MIN) {
            result.addWarning("可用内存一般: " + maxMemory + " MB (建议" + (MEMORY_THRESHOLD_GOOD / 1024) + "GB+)");
        } else {
            result.addError("可用内存不足: " + maxMemory + " MB (至少需要" + (MEMORY_THRESHOLD_MIN / 1024) + "GB)");
        }
        
        // 3. 检查处理器核心数
        logger.info("[3/5] 检查处理器核心数...");
        int availableProcessors = runtime.availableProcessors();
        logger.info("可用处理器核心数: {}", availableProcessors);
        
        if (availableProcessors >= CPU_THRESHOLD_GOOD) {
            result.addPass("处理器核心数充足: " + availableProcessors);
        } else {
            result.addWarning("处理器核心数较少: " + availableProcessors + " (建议" + CPU_THRESHOLD_GOOD + "核+)");
        }
        
        // 4. 检查操作系统
        logger.info("[4/5] 检查操作系统...");
        String osName = System.getProperty("os.name");
        String osArch = System.getProperty("os.arch");
        logger.info("操作系统: {} ({})", osName, osArch);
        result.addPass("操作系统: " + osName + " (" + osArch + ")");
        
        // 5. 检查临时目录
        logger.info("[5/5] 检查临时目录...");
        String tempDir = System.getProperty("java.io.tmpdir");
        File temp = new File(tempDir);
        if (temp.exists() && temp.canWrite()) {
            result.addPass("临时目录可用: " + tempDir);
        } else {
            result.addError("临时目录不可用: " + tempDir);
        }
        
        // 输出结果摘要
        logger.info("");
        logger.info(SEPARATOR);
        logger.info("环境验证结果");
        logger.info(SEPARATOR);
        
        result.printSummary();
        
        return result;
    }
    
    /**
     * 验证数据目录
     */
    public static DataValidationResult validateDataDirectory(String dataDir, int expectedClasses) {
        logger.info("");
        logger.info(SEPARATOR);
        logger.info("数据目录验证");
        logger.info(SEPARATOR);
        logger.info("数据目录: {}", dataDir);
        logger.info("预期类别数: {}", expectedClasses);
        logger.info("");
        
        DataValidationResult result = new DataValidationResult();
        
        File dir = new File(dataDir);
        
        // 1. 检查目录是否存在
        logger.info("[1/6] 检查目录是否存在...");
        if (!dir.exists()) {
            result.addError("数据目录不存在: " + dataDir);
            result.setValid(false);
            result.printSummary();
            return result;
        }
        result.addPass("数据目录存在: " + dataDir);
        
        // 2. 检查是否是目录
        logger.info("[2/6] 检查是否是目录...");
        if (!dir.isDirectory()) {
            result.addError("路径不是目录: " + dataDir);
            result.setValid(false);
            result.printSummary();
            return result;
        }
        result.addPass("路径是有效目录");
        
        // 3. 检查子目录（类别）
        logger.info("[3/6] 检查类别子目录...");
        File[] classDirs = dir.listFiles(File::isDirectory);
        
        if (classDirs == null || classDirs.length == 0) {
            result.addError("数据目录下没有类别子目录");
            result.addInfo("请按以下结构组织数据:");
            result.addInfo("  " + dataDir + "/");
            result.addInfo("    ├── class0/");
            result.addInfo("    │   ├── image1.jpg");
            result.addInfo("    │   └── image2.jpg");
            result.addInfo("    ├── class1/");
            result.addInfo("    │   └── ...");
            result.setValid(false);
            result.printSummary();
            return result;
        }
        
        result.addPass("找到 " + classDirs.length + " 个类别子目录");
        
        // 4. 检查类别数量
        logger.info("[4/6] 检查类别数量...");
        if (classDirs.length < expectedClasses) {
            result.addWarning("类别数量不足: 找到 " + classDirs.length + " 个, 预期 " + expectedClasses + " 个");
        } else if (classDirs.length > expectedClasses) {
            result.addWarning("类别数量超出: 找到 " + classDirs.length + " 个, 预期 " + expectedClasses + " 个");
        } else {
            result.addPass("类别数量符合预期: " + classDirs.length);
        }
        
        // 5. 检查每个类别的图像数量
        logger.info("[5/6] 检查每个类别的图像数量...");
        int totalImages = 0;
        int totalInvalidImages = 0;
        int minImages = Integer.MAX_VALUE;
        int maxImages = 0;
        String minClass = "";
        String maxClass = "";
        
        // 创建 ImagePreprocessor 用于验证图像有效性
        ImagePreprocessor imageValidator = new ImagePreprocessor(64, 64, true, false);
        
        for (File classDir : classDirs) {
            int validImageCount = 0;
            int invalidImageCount = 0;
            
            // 第一步：按扩展名过滤
            File[] files = classDir.listFiles((d, name) -> {
                String lowerName = name.toLowerCase();
                for (String ext : SUPPORTED_IMAGE_EXTENSIONS) {
                    if (lowerName.endsWith(ext)) {
                        return true;
                    }
                }
                return false;
            });
            
            if (files != null) {
                // 第二步：实际验证图像有效性
                for (File file : files) {
                    String filePath = file.getAbsolutePath();
                    if (imageValidator.isValidImage(filePath)) {
                        validImageCount++;
                    } else {
                        invalidImageCount++;
                        totalInvalidImages++;
                        logger.warn("类别 {} 中发现无效图像: {}", classDir.getName(), file.getName());
                    }
                }
            }
            
            totalImages += validImageCount;
            
            if (validImageCount < minImages) {
                minImages = validImageCount;
                minClass = classDir.getName();
            }
            if (validImageCount > maxImages) {
                maxImages = validImageCount;
                maxClass = classDir.getName();
            }
            
            // 记录日志
            if (invalidImageCount > 0) {
                logger.info("  {}: {} 张有效图像, {} 张无效图像", 
                    classDir.getName(), validImageCount, invalidImageCount);
            } else {
                logger.info("  {}: {} 张图像", classDir.getName(), validImageCount);
            }
            
            // 检查图像数量是否足够
            if (validImageCount == 0) {
                result.addWarning("类别 " + classDir.getName() + " 没有有效图像");
            } else if (validImageCount < MIN_IMAGES_PER_CLASS) {
                result.addWarning("类别 " + classDir.getName() + " 有效图像数量较少: " 
                    + validImageCount + " (建议至少" + MIN_IMAGES_PER_CLASS + "张)");
            }
            
            // 如果有无效图像，添加警告
            if (invalidImageCount > 0) {
                result.addWarning("类别 " + classDir.getName() + " 中存在 " 
                    + invalidImageCount + " 张无效图像（扩展名正确但格式损坏）");
            }
        }
        
        // 记录总的无效图像数量
        if (totalInvalidImages > 0) {
            result.addWarning("数据目录中共发现 " + totalInvalidImages + " 张无效图像");
            result.addInfo("建议使用 ImagePreprocessor.cleanDataset() 清理无效图像");
        }
        
        result.addPass("总图像数: " + totalImages);
        result.addInfo("最少图像类别: " + minClass + " (" + minImages + " 张)");
        result.addInfo("最多图像类别: " + maxClass + " (" + maxImages + " 张)");
        
        // 6. 检查数据平衡性
        logger.info("[6/6] 检查数据平衡性...");
        double avgImages = (double) totalImages / classDirs.length;
        double imbalanceRatio = (double) maxImages / Math.max(1, minImages);
        
        if (imbalanceRatio > IMBALANCE_RATIO_SEVERE) {
            result.addWarning("数据严重不平衡: 最大/最小类别比例 = " + String.format("%.2f", imbalanceRatio));
            result.addInfo("建议使用数据增强或类别加权来缓解不平衡问题");
        } else if (imbalanceRatio > IMBALANCE_RATIO_MODERATE) {
            result.addWarning("数据轻度不平衡: 最大/最小类别比例 = " + String.format("%.2f", imbalanceRatio));
        } else {
            result.addPass("数据相对平衡: 最大/最小类别比例 = " + String.format("%.2f", imbalanceRatio));
        }
        
        // 设置统计信息
        result.setTotalClasses(classDirs.length);
        result.setTotalImages(totalImages);
        result.setAvgImagesPerClass(avgImages);
        result.setImbalanceRatio(imbalanceRatio);
        
        // 输出结果摘要
        logger.info("");
        logger.info(SEPARATOR);
        logger.info("数据验证结果");
        logger.info(SEPARATOR);
        
        result.printSummary();
        
        return result;
    }
    
    /**
     * 运行完整的系统验证
     */
    public static void runFullValidation(String dataDir, int expectedClasses) {
        // 验证环境
        ValidationResult envResult = validateEnvironment();
        
        // 验证数据
        DataValidationResult dataResult = validateDataDirectory(dataDir, expectedClasses);
        
        // 输出最终建议
        logger.info("");
        logger.info(SEPARATOR);
        logger.info("最终建议");
        logger.info(SEPARATOR);
        
        if (envResult.hasErrors() || !dataResult.isValid()) {
            logger.error("【需要修复的问题】");
            for (String error : envResult.getErrors()) {
                logger.error("  - 环境: {}", error);
            }
            for (String error : dataResult.getErrors()) {
                logger.error("  - 数据: {}", error);
            }
            
            logger.info("");
            logger.info("请先修复上述问题后再运行训练。");
        } else {
            logger.info("【系统状态良好】");
            logger.info("所有关键检查已通过，可以开始训练模型。");
            
            if (envResult.hasWarnings() || dataResult.hasWarnings()) {
                logger.info("");
                logger.info("【注意事项】");
                for (String warning : envResult.getWarnings()) {
                    logger.warn("  - 环境: {}", warning);
                }
                for (String warning : dataResult.getWarnings()) {
                    logger.warn("  - 数据: {}", warning);
                }
            }
            
            logger.info("");
            logger.info("建议的下一步操作:");
            logger.info("1. 使用 'train' 命令开始训练模型");
            logger.info("2. 监控训练过程中的损失和准确率");
            logger.info("3. 根据验证结果调整超参数");
        }
    }
    
    /**
     * 验证结果基类
     */
    public static class ValidationResult {
        protected final List<String> passes;
        protected final List<String> warnings;
        protected final List<String> errors;
        protected final List<String> infos;
        
        public ValidationResult() {
            this.passes = new java.util.ArrayList<>();
            this.warnings = new java.util.ArrayList<>();
            this.errors = new java.util.ArrayList<>();
            this.infos = new java.util.ArrayList<>();
        }
        
        public void addPass(String message) { passes.add(message); }
        public void addWarning(String message) { warnings.add(message); }
        public void addError(String message) { errors.add(message); }
        public void addInfo(String message) { infos.add(message); }
        
        public boolean hasPasses() { return !passes.isEmpty(); }
        public boolean hasWarnings() { return !warnings.isEmpty(); }
        public boolean hasErrors() { return !errors.isEmpty(); }
        public boolean hasInfos() { return !infos.isEmpty(); }
        
        public List<String> getPasses() { return passes; }
        public List<String> getWarnings() { return warnings; }
        public List<String> getErrors() { return errors; }
        public List<String> getInfos() { return infos; }
        
        public void printSummary() {
            if (!passes.isEmpty()) {
                logger.info("");
                logger.info("【通过项】({})", passes.size());
                for (String p : passes) {
                    logger.info("  ✓ {}", p);
                }
            }
            
            if (!warnings.isEmpty()) {
                logger.info("");
                logger.info("【警告项】({})", warnings.size());
                for (String w : warnings) {
                    logger.warn("  ⚠ {}", w);
                }
            }
            
            if (!errors.isEmpty()) {
                logger.info("");
                logger.info("【错误项】({})", errors.size());
                for (String e : errors) {
                    logger.error("  ✗ {}", e);
                }
            }
            
            if (!infos.isEmpty()) {
                logger.info("");
                logger.info("【信息项】");
                for (String i : infos) {
                    logger.info("  ℹ {}", i);
                }
            }
        }
    }
    
    /**
     * 数据验证结果
     */
    public static class DataValidationResult extends ValidationResult {
        private boolean valid;
        private int totalClasses;
        private int totalImages;
        private double avgImagesPerClass;
        private double imbalanceRatio;
        
        public DataValidationResult() {
            super();
            this.valid = true;
        }
        
        public boolean isValid() { return valid; }
        public void setValid(boolean valid) { this.valid = valid; }
        public int getTotalClasses() { return totalClasses; }
        public void setTotalClasses(int totalClasses) { this.totalClasses = totalClasses; }
        public int getTotalImages() { return totalImages; }
        public void setTotalImages(int totalImages) { this.totalImages = totalImages; }
        public double getAvgImagesPerClass() { return avgImagesPerClass; }
        public void setAvgImagesPerClass(double avgImagesPerClass) { this.avgImagesPerClass = avgImagesPerClass; }
        public double getImbalanceRatio() { return imbalanceRatio; }
        public void setImbalanceRatio(double imbalanceRatio) { this.imbalanceRatio = imbalanceRatio; }
    }
}
