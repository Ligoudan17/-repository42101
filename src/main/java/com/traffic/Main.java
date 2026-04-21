package com.traffic;

import com.traffic.data.DatasetLoader;
import com.traffic.model.TrafficSignCNN;
import com.traffic.preprocessing.ImageAugmenter;
import com.traffic.preprocessing.ImagePreprocessor;
import com.traffic.training.ModelOptimizer;
import com.traffic.training.ModelTrainer;
import com.traffic.util.StringUtil;
import org.nd4j.evaluation.classification.Evaluation;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.DataSet;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.File;
import java.io.IOException;
import java.util.Map;
import java.util.Scanner;

/**
 * 交通标志识别系统主程序
 * 整合所有模块，提供训练、预测、评估等功能
 */
public class Main {
    private static final Logger logger = LoggerFactory.getLogger(Main.class);
    
    // 分隔线长度和分隔符
    private static final int SEPARATOR_LENGTH = 60;
    private static final String SEPARATOR = StringUtil.repeat("=", SEPARATOR_LENGTH);
    
    // 默认配置参数
    private static final int DEFAULT_IMAGE_WIDTH = 64;
    private static final int DEFAULT_IMAGE_HEIGHT = 64;
    private static final int DEFAULT_NUM_CHANNELS = 3;
    private static final int DEFAULT_NUM_CLASSES = 43; // GTSRB数据集有43类
    private static final double DEFAULT_LEARNING_RATE = 0.001;
    private static final double DEFAULT_DROPOUT_RATE = 0.5;
    private static final int DEFAULT_NUM_EPOCHS = 100;
    private static final int DEFAULT_BATCH_SIZE = 32;
    private static final double DEFAULT_TRAIN_RATIO = 0.8;
    private static final int DEFAULT_AUGMENT_COUNT = 3;
    
    public static void main(String[] args) {
        logger.info(SEPARATOR);
        logger.info("交通标志识别系统启动");
        logger.info("基于CNN深度学习网络");
        logger.info(SEPARATOR);
        
        // 解析命令行参数
        if (args.length == 0) {
            showUsage();
            runInteractiveMode();
            return;
        }
        
        String command = args[0].toLowerCase();
        
        switch (command) {
            case "train":
                handleTrainCommand(args);
                break;
            case "predict":
                handlePredictCommand(args);
                break;
            case "evaluate":
                handleEvaluateCommand(args);
                break;
            case "optimize":
                handleOptimizeCommand(args);
                break;
            case "info":
                showSystemInfo();
                break;
            default:
                logger.error("未知命令: {}", command);
                showUsage();
        }
    }
    
    /**
     * 显示使用说明
     */
    private static void showUsage() {
        logger.info("");
        logger.info("使用方法:");
        logger.info("  java -jar traffic-sign-recognition.jar <command> [options]");
        logger.info("");
        logger.info("可用命令:");
        logger.info("  train    - 训练模型");
        logger.info("  predict  - 预测单张图像");
        logger.info("  evaluate - 评估模型性能");
        logger.info("  optimize - 优化模型参数");
        logger.info("  info     - 显示系统信息");
        logger.info("");
        logger.info("训练命令选项:");
        logger.info("  --dataDir=<path>      - 数据目录路径");
        logger.info("  --modelType=<type>    - 模型类型: standard/simple/lenet (默认: standard)");
        logger.info("  --epochs=<num>        - 训练轮数 (默认: 100)");
        logger.info("  --batchSize=<size>    - 批次大小 (默认: 32)");
        logger.info("  --learningRate=<rate> - 学习率 (默认: 0.001)");
        logger.info("  --dropout=<rate>      - Dropout率 (默认: 0.5)");
        logger.info("  --augment=<count>     - 数据增强数量 (默认: 3)");
        logger.info("  --saveModel=<path>    - 保存模型路径");
        logger.info("");
        logger.info("预测命令选项:");
        logger.info("  --image=<path>        - 图像路径");
        logger.info("  --model=<path>        - 模型路径");
        logger.info("  --dataDir=<path>      - 数据目录（用于类别映射）");
        logger.info("");
        logger.info("示例:");
        logger.info("  训练: java -jar app.jar train --dataDir=./data --epochs=50");
        logger.info("  预测: java -jar app.jar predict --image=./test.png --model=./model.zip");
        logger.info("");
    }
    
    /**
     * 交互模式
     */
    private static void runInteractiveMode() {
        logger.info("");
        logger.info("进入交互模式...");
        logger.info("");
        
        Scanner scanner = new Scanner(System.in);
        
        while (true) {
            logger.info("请选择操作:");
            logger.info("1. 训练模型");
            logger.info("2. 预测图像");
            logger.info("3. 评估模型");
            logger.info("4. 查看系统信息");
            logger.info("5. 退出");
            logger.info("");
            logger.info("请输入选项 (1-5): ");
            
            String input = scanner.nextLine().trim();
            
            switch (input) {
                case "1":
                    runInteractiveTrain(scanner);
                    break;
                case "2":
                    runInteractivePredict(scanner);
                    break;
                case "3":
                    runInteractiveEvaluate(scanner);
                    break;
                case "4":
                    showSystemInfo();
                    break;
                case "5":
                    logger.info("感谢使用，再见！");
                    scanner.close();
                    return;
                default:
                    logger.warn("无效选项，请重新输入");
            }
        }
    }
    
    /**
     * 交互模式训练
     */
    private static void runInteractiveTrain(Scanner scanner) {
        logger.info("");
        logger.info("=== 训练模型 ===");
        logger.info("");
        
        // 获取数据目录
        logger.info("请输入数据目录路径 (默认: ./data): ");
        String dataDir = scanner.nextLine().trim();
        if (dataDir.isEmpty()) {
            dataDir = "./data";
        }
        
        // 检查数据目录
        File dir = new File(dataDir);
        if (!dir.exists() || !dir.isDirectory()) {
            logger.error("数据目录不存在: {}", dataDir);
            logger.info("请先创建数据目录并按类别组织图像");
            logger.info("目录结构示例:");
            logger.info("  data/");
            logger.info("    ├── class0/");
            logger.info("    │   ├── image1.jpg");
            logger.info("    │   └── image2.jpg");
            logger.info("    ├── class1/");
            logger.info("    │   └── image3.jpg");
            return;
        }
        
        // 获取模型类型
        logger.info("请选择模型类型 (1=标准, 2=简化, 3=LeNet) [默认: 1]: ");
        String modelTypeInput = scanner.nextLine().trim();
        String modelType = "standard";
        if ("2".equals(modelTypeInput)) {
            modelType = "simple";
        } else if ("3".equals(modelTypeInput)) {
            modelType = "lenet";
        }
        
        // 获取训练轮数
        logger.info("请输入训练轮数 [默认: 100]: ");
        String epochsInput = scanner.nextLine().trim();
        int epochs = DEFAULT_NUM_EPOCHS;
        try {
            if (!epochsInput.isEmpty()) {
                epochs = Integer.parseInt(epochsInput);
            }
        } catch (NumberFormatException e) {
            logger.warn("无效的轮数，使用默认值: {}", DEFAULT_NUM_EPOCHS);
        }
        
        // 获取批次大小
        logger.info("请输入批次大小 [默认: 32]: ");
        String batchInput = scanner.nextLine().trim();
        int batchSize = DEFAULT_BATCH_SIZE;
        try {
            if (!batchInput.isEmpty()) {
                batchSize = Integer.parseInt(batchInput);
            }
        } catch (NumberFormatException e) {
            logger.warn("无效的批次大小，使用默认值: {}", DEFAULT_BATCH_SIZE);
        }
        
        // 执行训练
        try {
            trainModel(dataDir, modelType, epochs, batchSize, 
                      DEFAULT_LEARNING_RATE, DEFAULT_DROPOUT_RATE, DEFAULT_AUGMENT_COUNT);
        } catch (Exception e) {
            logger.error("训练失败: {}", e.getMessage(), e);
        }
    }
    
    /**
     * 交互模式预测
     */
    private static void runInteractivePredict(Scanner scanner) {
        logger.info("");
        logger.info("=== 预测图像 ===");
        logger.info("");
        
        logger.info("请输入图像路径: ");
        String imagePath = scanner.nextLine().trim();
        
        if (imagePath.isEmpty()) {
            logger.warn("图像路径不能为空");
            return;
        }
        
        File imageFile = new File(imagePath);
        if (!imageFile.exists()) {
            logger.error("图像文件不存在: {}", imagePath);
            return;
        }
        
        logger.info("请输入模型路径 (可选): ");
        String modelPath = scanner.nextLine().trim();
        
        // TODO: 实现预测功能
        logger.info("预测功能需要已训练的模型");
        logger.info("请先使用训练功能训练模型");
    }
    
    /**
     * 交互模式评估
     */
    private static void runInteractiveEvaluate(Scanner scanner) {
        logger.info("");
        logger.info("=== 评估模型 ===");
        logger.info("");
        
        logger.info("评估功能需要已训练的模型和测试数据");
        logger.info("请先使用训练功能训练模型");
    }
    
    /**
     * 显示系统信息
     */
    private static void showSystemInfo() {
        logger.info("");
        logger.info(SEPARATOR);
        logger.info("系统信息");
        logger.info(SEPARATOR);
        logger.info("");
        logger.info("【项目概述】");
        logger.info("项目名称: 交通标志识别系统");
        logger.info("技术框架: DeepLearning4J + JavaCV");
        logger.info("核心算法: 卷积神经网络 (CNN)");
        logger.info("");
        logger.info("【主要功能模块】");
        logger.info("1. 数据预处理");
        logger.info("   - 图像清洗：去除噪声、损坏图像");
        logger.info("   - 图像归一化：像素值缩放到[0,1]");
        logger.info("   - 图像增强：旋转、平移、缩放、翻转、噪声");
        logger.info("");
        logger.info("2. CNN模型设计");
        logger.info("   - 标准模型：4组卷积+池化+Dropout");
        logger.info("   - 简化模型：适合小数据集");
        logger.info("   - LeNet-5风格：经典结构");
        logger.info("");
        logger.info("3. 训练与优化");
        logger.info("   - 早停机制：防止过拟合");
        logger.info("   - 验证集监控：实时评估");
        logger.info("   - 网格搜索：自动调参");
        logger.info("   - 交叉验证：评估鲁棒性");
        logger.info("");
        logger.info("【默认配置】");
        logger.info("图像尺寸: {}x{}", DEFAULT_IMAGE_WIDTH, DEFAULT_IMAGE_HEIGHT);
        logger.info("通道数: {}", DEFAULT_NUM_CHANNELS);
        logger.info("类别数: {}", DEFAULT_NUM_CLASSES);
        logger.info("学习率: {}", DEFAULT_LEARNING_RATE);
        logger.info("Dropout率: {}", DEFAULT_DROPOUT_RATE);
        logger.info("训练轮数: {}", DEFAULT_NUM_EPOCHS);
        logger.info("批次大小: {}", DEFAULT_BATCH_SIZE);
        logger.info("");
        logger.info("【数据目录结构要求】");
        logger.info("data/");
        logger.info("├── class0/          (类别0的图像)");
        logger.info("│   ├── image1.jpg");
        logger.info("│   ├── image2.jpg");
        logger.info("│   └── ...");
        logger.info("├── class1/          (类别1的图像)");
        logger.info("│   └── ...");
        logger.info("└── ...");
        logger.info("");
        logger.info("【支持的图像格式】");
        logger.info("JPG, JPEG, PNG, BMP");
        logger.info("");
        logger.info(SEPARATOR);
    }
    
    /**
     * 处理训练命令
     */
    private static void handleTrainCommand(String[] args) {
        // 解析参数
        String dataDir = "./data";
        String modelType = "standard";
        int epochs = DEFAULT_NUM_EPOCHS;
        int batchSize = DEFAULT_BATCH_SIZE;
        double learningRate = DEFAULT_LEARNING_RATE;
        double dropoutRate = DEFAULT_DROPOUT_RATE;
        int augmentCount = DEFAULT_AUGMENT_COUNT;
        String savePath = null;
        
        for (int i = 1; i < args.length; i++) {
            String arg = args[i];
            if (arg.startsWith("--dataDir=")) {
                dataDir = arg.substring("--dataDir=".length());
            } else if (arg.startsWith("--modelType=")) {
                modelType = arg.substring("--modelType=".length());
            } else if (arg.startsWith("--epochs=")) {
                epochs = Integer.parseInt(arg.substring("--epochs=".length()));
            } else if (arg.startsWith("--batchSize=")) {
                batchSize = Integer.parseInt(arg.substring("--batchSize=".length()));
            } else if (arg.startsWith("--learningRate=")) {
                learningRate = Double.parseDouble(arg.substring("--learningRate=".length()));
            } else if (arg.startsWith("--dropout=")) {
                dropoutRate = Double.parseDouble(arg.substring("--dropout=".length()));
            } else if (arg.startsWith("--augment=")) {
                augmentCount = Integer.parseInt(arg.substring("--augment=".length()));
            } else if (arg.startsWith("--saveModel=")) {
                savePath = arg.substring("--saveModel=".length());
            }
        }
        
        try {
            trainModel(dataDir, modelType, epochs, batchSize, learningRate, dropoutRate, augmentCount);
        } catch (Exception e) {
            logger.error("训练失败: {}", e.getMessage(), e);
        }
    }
    
    /**
     * 处理预测命令
     */
    private static void handlePredictCommand(String[] args) {
        String imagePath = null;
        String modelPath = null;
        String dataDir = "./data";
        
        for (int i = 1; i < args.length; i++) {
            String arg = args[i];
            if (arg.startsWith("--image=")) {
                imagePath = arg.substring("--image=".length());
            } else if (arg.startsWith("--model=")) {
                modelPath = arg.substring("--model=".length());
            } else if (arg.startsWith("--dataDir=")) {
                dataDir = arg.substring("--dataDir=".length());
            }
        }
        
        if (imagePath == null) {
            logger.error("请指定图像路径: --image=<path>");
            return;
        }
        
        logger.info("预测功能需要已训练的模型");
        logger.info("图像路径: {}", imagePath);
    }
    
    /**
     * 处理评估命令
     */
    private static void handleEvaluateCommand(String[] args) {
        logger.info("评估命令需要已训练的模型和测试数据");
    }
    
    /**
     * 处理优化命令
     */
    private static void handleOptimizeCommand(String[] args) {
        logger.info("优化命令用于自动调参");
    }
    
    /**
     * 训练模型
     */
    private static void trainModel(String dataDir, String modelType, int epochs, int batchSize,
                                   double learningRate, double dropoutRate, int augmentCount) throws IOException {
        logger.info("");
        logger.info(SEPARATOR);
        logger.info("开始训练模型");
        logger.info(SEPARATOR);
        logger.info("数据目录: {}", dataDir);
        logger.info("模型类型: {}", modelType);
        logger.info("训练轮数: {}", epochs);
        logger.info("批次大小: {}", batchSize);
        logger.info("学习率: {}", learningRate);
        logger.info("Dropout率: {}", dropoutRate);
        logger.info("数据增强数量: {}", augmentCount);
        logger.info("");
        
        // 1. 创建图像预处理器
        logger.info("[1/5] 创建图像预处理器...");
        ImagePreprocessor preprocessor = new ImagePreprocessor(
            DEFAULT_IMAGE_WIDTH, DEFAULT_IMAGE_HEIGHT, true, false);
        
        // 2. 清洗数据
        logger.info("[2/5] 清洗数据...");
        int cleanedCount = preprocessor.cleanDataset(dataDir);
        logger.info("清洗完成，删除 {} 张无效图像", cleanedCount);
        
        // 3. 加载数据集
        logger.info("[3/5] 加载数据集...");
        DatasetLoader loader = new DatasetLoader(preprocessor, DEFAULT_NUM_CLASSES);
        
        // 配置数据增强
        ImageAugmenter augmenter = loader.getAugmenter();
        augmenter.setRotationRange(15.0);
        augmenter.setWidthShiftRange(0.1);
        augmenter.setHeightShiftRange(0.1);
        augmenter.setZoomRange(0.1);
        augmenter.setBrightnessRange(0.2);
        augmenter.setNoiseLevel(0.05);
        
        // 加载带增强的数据集
        Map<String, DataSet> dataset;
        if (augmentCount > 0) {
            dataset = loader.loadDatasetWithAugmentation(dataDir, DEFAULT_TRAIN_RATIO, augmentCount);
        } else {
            dataset = loader.loadDataset(dataDir, DEFAULT_TRAIN_RATIO);
        }
        
        DataSet trainData = dataset.get("train");
        DataSet testData = dataset.get("test");
        
        if (trainData == null || testData == null) {
            throw new IOException("数据集加载失败");
        }
        
        // 4. 创建CNN模型
        logger.info("[4/5] 创建CNN模型...");
        TrafficSignCNN cnnModel = new TrafficSignCNN(
            DEFAULT_IMAGE_WIDTH, DEFAULT_IMAGE_HEIGHT,
            DEFAULT_NUM_CHANNELS, DEFAULT_NUM_CLASSES,
            learningRate, dropoutRate);
        
        // 根据模型类型选择不同结构
        switch (modelType.toLowerCase()) {
            case "simple":
                cnnModel.buildSimpleModel();
                break;
            case "lenet":
                cnnModel.buildLeNetModel();
                break;
            case "standard":
            default:
                // 使用默认构建的模型
                break;
        }
        
        // 5. 训练模型
        logger.info("[5/5] 训练模型...");
        ModelTrainer trainer = new ModelTrainer(cnnModel);
        trainer.setNumEpochs(epochs);
        trainer.setBatchSize(batchSize);
        trainer.setEarlyStoppingEnabled(true);
        trainer.setEarlyStoppingPatience(10);
        
        ModelTrainer.TrainingResult result = trainer.train(trainData, testData);
        
        // 输出训练结果
        logger.info("");
        logger.info(SEPARATOR);
        logger.info("训练完成");
        logger.info(SEPARATOR);
        logger.info("");
        logger.info("【训练结果】");
        logger.info("最佳验证准确率: {:.2f}% (Epoch {})",
            result.getBestValidationAccuracy() * 100, result.getBestEpoch());
        
        // 输出详细评估
        Evaluation eval = result.getFinalEvaluation();
        logger.info("");
        logger.info("【测试集评估】");
        logger.info("准确率: {:.2f}%", eval.accuracy() * 100);
        logger.info("精确率: {:.2f}%", eval.precision() * 100);
        logger.info("召回率: {:.2f}%", eval.recall() * 100);
        logger.info("F1分数: {:.2f}%", eval.f1() * 100);
        
        // 分析过拟合
        ModelOptimizer optimizer = new ModelOptimizer(cnnModel, trainer);
        ModelOptimizer.OverfittingAnalysis analysis = optimizer.analyzeOverfitting(
            result.getTrainLossHistory(),
            result.getValidationLossHistory(),
            result.getValidationAccuracyHistory(),
            result.getValidationAccuracyHistory()
        );
        
        logger.info("");
        logger.info("【过拟合分析】");
        logger.info("诊断结果: {}", analysis.getDiagnosis());
        if (analysis.isOverfitting()) {
            logger.info("建议措施:");
            logger.info("  1. 增加数据增强强度");
            logger.info("  2. 增加Dropout率");
            logger.info("  3. 减少训练轮数");
            logger.info("  4. 增加L2正则化");
        }
        
        logger.info("");
        logger.info(SEPARATOR);
        logger.info("训练流程结束");
        logger.info(SEPARATOR);
    }
}
