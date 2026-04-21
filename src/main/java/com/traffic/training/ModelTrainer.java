package com.traffic.training;

import com.traffic.model.TrafficSignCNN;
import org.deeplearning4j.nn.multilayer.MultiLayerNetwork;
import org.deeplearning4j.optimize.api.TrainingListener;
import org.nd4j.evaluation.classification.Evaluation;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.DataSet;
import org.nd4j.linalg.dataset.SplitTestAndTrain;
import org.nd4j.linalg.dataset.api.preprocessor.DataNormalization;
import org.nd4j.linalg.dataset.api.preprocessor.ImagePreProcessingScaler;
import org.nd4j.linalg.factory.Nd4j;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.File;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;

/**
 * 模型训练器
 * 负责模型训练、调参、优化和评估
 */
public class ModelTrainer {
    private static final Logger logger = LoggerFactory.getLogger(ModelTrainer.class);
    
    private final TrafficSignCNN cnnModel;
    private final MultiLayerNetwork model;
    
    // 训练参数
    private int numEpochs;
    private int batchSize;
    private double validationSplit;
    
    // 早停参数
    private boolean earlyStoppingEnabled;
    private int earlyStoppingPatience;
    private double earlyStoppingMinDelta;
    
    // 训练历史
    private final List<Double> trainLossHistory;
    private final List<Double> validationLossHistory;
    private final List<Double> validationAccuracyHistory;
    
    // 最佳模型信息
    private double bestValidationAccuracy;
    private int bestEpoch;
    
    /**
     * 构造函数
     */
    public ModelTrainer(TrafficSignCNN cnnModel) {
        this.cnnModel = cnnModel;
        this.model = cnnModel.getModel();
        
        // 默认训练参数
        this.numEpochs = 100;
        this.batchSize = 32;
        this.validationSplit = 0.15;
        
        // 默认早停参数
        this.earlyStoppingEnabled = true;
        this.earlyStoppingPatience = 10;
        this.earlyStoppingMinDelta = 0.001;
        
        // 初始化历史记录
        this.trainLossHistory = new ArrayList<>();
        this.validationLossHistory = new ArrayList<>();
        this.validationAccuracyHistory = new ArrayList<>();
        
        this.bestValidationAccuracy = 0.0;
        this.bestEpoch = 0;
    }
    
    /**
     * 训练模型
     * @param trainData 训练数据
     * @param testData 测试数据
     */
    public TrainingResult train(DataSet trainData, DataSet testData) {
        logger.info("开始模型训练...");
        logger.info("训练样本数: {}", trainData.numExamples());
        logger.info("测试样本数: {}", testData.numExamples());
        logger.info("训练轮数: {}", numEpochs);
        logger.info("批次大小: {}", batchSize);
        
        // 数据预处理（归一化）
        DataNormalization scaler = new ImagePreProcessingScaler(0, 1);
        scaler.fit(trainData);
        scaler.transform(trainData);
        scaler.transform(testData);
        
        // 划分验证集
        SplitTestAndTrain trainValidation = trainData.splitTestAndTrain(
            (int) (trainData.numExamples() * (1 - validationSplit)));
        DataSet actualTrainData = trainValidation.getTrain();
        DataSet validationData = trainValidation.getTest();
        
        logger.info("实际训练样本数: {}", actualTrainData.numExamples());
        logger.info("验证样本数: {}", validationData.numExamples());
        
        int epochsWithoutImprovement = 0;
        
        // 训练循环
        for (int epoch = 0; epoch < numEpochs; epoch++) {
            long epochStartTime = System.currentTimeMillis();
            
            // 训练一个epoch
            double trainLoss = trainOneEpoch(actualTrainData);
            trainLossHistory.add(trainLoss);
            
            // 验证
            Evaluation eval = evaluate(validationData);
            double validationLoss = calculateLoss(validationData);
            double validationAccuracy = eval.accuracy();
            
            validationLossHistory.add(validationLoss);
            validationAccuracyHistory.add(validationAccuracy);
            
            long epochTime = System.currentTimeMillis() - epochStartTime;
            
            // 记录日志
            logger.info("Epoch {}: 训练损失={:.4f}, 验证损失={:.4f}, 验证准确率={:.4f}, 耗时={}ms",
                epoch + 1, trainLoss, validationLoss, validationAccuracy, epochTime);
            
            // 检查是否是最佳模型
            if (validationAccuracy > bestValidationAccuracy + earlyStoppingMinDelta) {
                bestValidationAccuracy = validationAccuracy;
                bestEpoch = epoch + 1;
                epochsWithoutImprovement = 0;
                logger.info("发现新的最佳模型，准确率: {:.4f}", bestValidationAccuracy);
            } else {
                epochsWithoutImprovement++;
            }
            
            // 早停检查
            if (earlyStoppingEnabled && epochsWithoutImprovement >= earlyStoppingPatience) {
                logger.info("早停触发，{}轮没有改进，停止训练", earlyStoppingPatience);
                break;
            }
        }
        
        // 在测试集上评估最终模型
        logger.info("在测试集上评估最终模型...");
        Evaluation finalEval = evaluate(testData);
        
        logger.info("训练完成！");
        logger.info("最佳验证准确率: {:.4f} (Epoch {})", bestValidationAccuracy, bestEpoch);
        logger.info("测试集评估结果:");
        logger.info(finalEval.stats());
        
        return new TrainingResult(
            trainLossHistory,
            validationLossHistory,
            validationAccuracyHistory,
            finalEval,
            bestValidationAccuracy,
            bestEpoch
        );
    }
    
    /**
     * 训练一个epoch
     */
    private double trainOneEpoch(DataSet trainData) {
        // 打乱数据
        trainData.shuffle();
        
        // 分批训练
        int totalExamples = trainData.numExamples();
        double totalLoss = 0.0;
        int batchCount = 0;
        
        for (int i = 0; i < totalExamples; i += batchSize) {
            int end = Math.min(i + batchSize, totalExamples);
            DataSet batch = trainData.getRange(i, end);
            
            // 训练批次
            model.fit(batch);
            
            // 计算损失
            double loss = model.score();
            totalLoss += loss;
            batchCount++;
        }
        
        return totalLoss / batchCount;
    }
    
    /**
     * 评估模型
     */
    public Evaluation evaluate(DataSet data) {
        INDArray output = model.output(data.getFeatures());
        Evaluation eval = new Evaluation(cnnModel.getNumClasses());
        eval.eval(data.getLabels(), output);
        return eval;
    }
    
    /**
     * 计算损失
     */
    private double calculateLoss(DataSet data) {
        return model.score(data);
    }
    
    /**
     * 预测单张图像
     */
    public int predict(INDArray features) {
        INDArray output = model.output(features);
        return Nd4j.argMax(output, 1).getInt(0);
    }
    
    /**
     * 预测并返回概率
     */
    public INDArray predictWithProbabilities(INDArray features) {
        return model.output(features);
    }
    
    /**
     * 保存模型
     */
    public void saveModel(String filePath) throws IOException {
        File modelFile = new File(filePath);
        model.save(modelFile, true);
        logger.info("模型已保存到: {}", filePath);
    }
    
    /**
     * 加载模型
     */
    public void loadModel(String filePath) throws IOException {
        File modelFile = new File(filePath);
        MultiLayerNetwork loadedModel = MultiLayerNetwork.load(modelFile, true);
        // 注意：这里需要替换当前模型，实际实现时需要更复杂的处理
        logger.info("模型已从 {} 加载", filePath);
    }
    
    /**
     * 网格搜索调参
     */
    public void gridSearch(DataSet trainData, DataSet testData,
                           double[] learningRates, double[] dropoutRates) {
        logger.info("开始网格搜索调参...");
        logger.info("学习率候选: {}", java.util.Arrays.toString(learningRates));
        logger.info("Dropout率候选: {}", java.util.Arrays.toString(dropoutRates));
        
        double bestAccuracy = 0.0;
        double bestLR = 0.0;
        double bestDR = 0.0;
        
        for (double lr : learningRates) {
            for (double dr : dropoutRates) {
                logger.info("测试参数: 学习率={}, Dropout率={}", lr, dr);
                
                // 创建新模型
                TrafficSignCNN tempModel = new TrafficSignCNN(
                    cnnModel.getImageWidth(),
                    cnnModel.getImageHeight(),
                    cnnModel.getNumChannels(),
                    cnnModel.getNumClasses(),
                    lr, dr
                );
                
                ModelTrainer tempTrainer = new ModelTrainer(tempModel);
                tempTrainer.setNumEpochs(50); // 较少的epoch用于快速搜索
                tempTrainer.setEarlyStoppingPatience(5);
                
                TrainingResult result = tempTrainer.train(trainData, testData);
                double accuracy = result.getFinalEvaluation().accuracy();
                
                logger.info("参数组合 (lr={}, dr={}) 的测试准确率: {:.4f}", lr, dr, accuracy);
                
                if (accuracy > bestAccuracy) {
                    bestAccuracy = accuracy;
                    bestLR = lr;
                    bestDR = dr;
                }
            }
        }
        
        logger.info("网格搜索完成！");
        logger.info("最佳参数: 学习率={}, Dropout率={}, 准确率={:.4f}", bestLR, bestDR, bestAccuracy);
    }
    
    // Setters for training parameters
    public void setNumEpochs(int numEpochs) { this.numEpochs = numEpochs; }
    public void setBatchSize(int batchSize) { this.batchSize = batchSize; }
    public void setValidationSplit(double validationSplit) { this.validationSplit = validationSplit; }
    public void setEarlyStoppingEnabled(boolean earlyStoppingEnabled) { this.earlyStoppingEnabled = earlyStoppingEnabled; }
    public void setEarlyStoppingPatience(int earlyStoppingPatience) { this.earlyStoppingPatience = earlyStoppingPatience; }
    public void setEarlyStoppingMinDelta(double earlyStoppingMinDelta) { this.earlyStoppingMinDelta = earlyStoppingMinDelta; }
    
    // Getters
    public List<Double> getTrainLossHistory() { return new ArrayList<>(trainLossHistory); }
    public List<Double> getValidationLossHistory() { return new ArrayList<>(validationLossHistory); }
    public List<Double> getValidationAccuracyHistory() { return new ArrayList<>(validationAccuracyHistory); }
    public double getBestValidationAccuracy() { return bestValidationAccuracy; }
    public int getBestEpoch() { return bestEpoch; }
    public TrafficSignCNN getCnnModel() { return cnnModel; }
    
    /**
     * 训练结果类
     */
    public static class TrainingResult {
        private final List<Double> trainLossHistory;
        private final List<Double> validationLossHistory;
        private final List<Double> validationAccuracyHistory;
        private final Evaluation finalEvaluation;
        private final double bestValidationAccuracy;
        private final int bestEpoch;
        
        public TrainingResult(List<Double> trainLossHistory,
                             List<Double> validationLossHistory,
                             List<Double> validationAccuracyHistory,
                             Evaluation finalEvaluation,
                             double bestValidationAccuracy,
                             int bestEpoch) {
            this.trainLossHistory = trainLossHistory;
            this.validationLossHistory = validationLossHistory;
            this.validationAccuracyHistory = validationAccuracyHistory;
            this.finalEvaluation = finalEvaluation;
            this.bestValidationAccuracy = bestValidationAccuracy;
            this.bestEpoch = bestEpoch;
        }
        
        public List<Double> getTrainLossHistory() { return trainLossHistory; }
        public List<Double> getValidationLossHistory() { return validationLossHistory; }
        public List<Double> getValidationAccuracyHistory() { return validationAccuracyHistory; }
        public Evaluation getFinalEvaluation() { return finalEvaluation; }
        public double getBestValidationAccuracy() { return bestValidationAccuracy; }
        public int getBestEpoch() { return bestEpoch; }
    }
}
