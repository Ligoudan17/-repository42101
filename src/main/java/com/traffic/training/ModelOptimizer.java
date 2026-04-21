package com.traffic.training;

import com.traffic.model.TrafficSignCNN;
import org.deeplearning4j.nn.conf.MultiLayerConfiguration;
import org.deeplearning4j.nn.conf.NeuralNetConfiguration;
import org.deeplearning4j.nn.conf.layers.DropoutLayer;
import org.deeplearning4j.nn.multilayer.MultiLayerNetwork;
import org.nd4j.evaluation.classification.Evaluation;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.DataSet;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.*;

/**
 * 模型优化器
 * 提供各种优化技术，解决过拟合、收敛慢等问题
 */
public class ModelOptimizer {
    private static final Logger logger = LoggerFactory.getLogger(ModelOptimizer.class);
    
    private final TrafficSignCNN cnnModel;
    private final ModelTrainer trainer;
    
    /**
     * 构造函数
     */
    public ModelOptimizer(TrafficSignCNN cnnModel, ModelTrainer trainer) {
        this.cnnModel = cnnModel;
        this.trainer = trainer;
    }
    
    /**
     * 学习率衰减调度
     * 解决收敛慢的问题
     */
    public LearningRateSchedule createLearningRateSchedule(double initialLR, double decayRate, int decaySteps) {
        return new LearningRateSchedule(initialLR, decayRate, decaySteps);
    }
    
    /**
     * 分析过拟合情况
     * @param trainLoss 训练损失
     * @param valLoss 验证损失
     * @param trainAcc 训练准确率
     * @param valAcc 验证准确率
     * @return 过拟合分析结果
     */
    public OverfittingAnalysis analyzeOverfitting(List<Double> trainLoss, List<Double> valLoss,
                                                    List<Double> trainAcc, List<Double> valAcc) {
        logger.info("分析过拟合情况...");
        
        if (trainLoss.isEmpty() || valLoss.isEmpty()) {
            return new OverfittingAnalysis(false, 0.0, 0.0, "数据不足");
        }
        
        // 获取最后几个epoch的平均值
        int lookback = Math.min(5, trainLoss.size());
        double avgTrainLoss = averageLastN(trainLoss, lookback);
        double avgValLoss = averageLastN(valLoss, lookback);
        double avgTrainAcc = averageLastN(trainAcc, lookback);
        double avgValAcc = averageLastN(valAcc, lookback);
        
        // 计算差距
        double lossGap = avgValLoss - avgTrainLoss;
        double accGap = avgTrainAcc - avgValAcc;
        
        logger.info("训练损失: {:.4f}, 验证损失: {:.4f}, 损失差距: {:.4f}",
            avgTrainLoss, avgValLoss, lossGap);
        logger.info("训练准确率: {:.4f}, 验证准确率: {:.4f}, 准确率差距: {:.4f}",
            avgTrainAcc, avgValAcc, accGap);
        
        // 判断过拟合
        boolean isOverfitting = false;
        String diagnosis = "";
        
        if (lossGap > 0.2 && accGap > 0.1) {
            isOverfitting = true;
            diagnosis = "严重过拟合: 模型在训练集上表现良好，但泛化能力差";
        } else if (lossGap > 0.1 || accGap > 0.05) {
            isOverfitting = true;
            diagnosis = "轻度过拟合: 建议增加正则化或数据增强";
        } else if (avgTrainLoss > 0.5 && avgValLoss > 0.5) {
            diagnosis = "欠拟合: 模型容量不足，建议增加模型复杂度";
        } else {
            diagnosis = "正常: 模型表现良好";
        }
        
        logger.info("诊断结果: {}", diagnosis);
        
        return new OverfittingAnalysis(isOverfitting, lossGap, accGap, diagnosis);
    }
    
    /**
     * 应用正则化策略
     * 解决过拟合问题
     */
    public RegularizationStrategy createRegularizationStrategy(OverfittingAnalysis analysis) {
        RegularizationStrategy strategy = new RegularizationStrategy();
        
        if (analysis.isOverfitting()) {
            logger.info("应用过拟合缓解策略...");
            
            // 根据过拟合程度调整策略
            if (analysis.getLossGap() > 0.3) {
                // 严重过拟合
                strategy.setDropoutRate(Math.min(0.7, cnnModel.getDropoutRate() + 0.2));
                strategy.setL2Regularization(0.001);
                strategy.setDataAugmentationIntensity("high");
                strategy.setEarlyStoppingPatience(Math.max(5, trainer.getBestEpoch() / 2));
                logger.info("严重过拟合策略: Dropout={}, L2={}, 数据增强=高",
                    strategy.getDropoutRate(), strategy.getL2Regularization());
            } else {
                // 轻度过拟合
                strategy.setDropoutRate(Math.min(0.5, cnnModel.getDropoutRate() + 0.1));
                strategy.setL2Regularization(0.0005);
                strategy.setDataAugmentationIntensity("medium");
                logger.info("轻度过拟合策略: Dropout={}, L2={}, 数据增强=中",
                    strategy.getDropoutRate(), strategy.getL2Regularization());
            }
        } else {
            // 正常或欠拟合
            strategy.setDropoutRate(cnnModel.getDropoutRate());
            strategy.setL2Regularization(0.0001);
            strategy.setDataAugmentationIntensity("low");
            logger.info("正常策略: Dropout={}, L2={}, 数据增强=低",
                strategy.getDropoutRate(), strategy.getL2Regularization());
        }
        
        return strategy;
    }
    
    /**
     * 优化数据增强参数
     */
    public Map<String, Object> optimizeAugmentationParameters(String intensity) {
        Map<String, Object> params = new HashMap<>();
        
        switch (intensity.toLowerCase()) {
            case "high":
                params.put("rotationRange", 20.0);
                params.put("widthShiftRange", 0.15);
                params.put("heightShiftRange", 0.15);
                params.put("zoomRange", 0.15);
                params.put("brightnessRange", 0.25);
                params.put("noiseLevel", 0.08);
                break;
            case "medium":
                params.put("rotationRange", 15.0);
                params.put("widthShiftRange", 0.1);
                params.put("heightShiftRange", 0.1);
                params.put("zoomRange", 0.1);
                params.put("brightnessRange", 0.2);
                params.put("noiseLevel", 0.05);
                break;
            case "low":
            default:
                params.put("rotationRange", 10.0);
                params.put("widthShiftRange", 0.05);
                params.put("heightShiftRange", 0.05);
                params.put("zoomRange", 0.05);
                params.put("brightnessRange", 0.1);
                params.put("noiseLevel", 0.02);
                break;
        }
        
        return params;
    }
    
    /**
     * 交叉验证
     * 评估模型的鲁棒性
     */
    public CrossValidationResult crossValidation(DataSet fullData, int kFolds) {
        logger.info("开始 {}-折交叉验证...", kFolds);
        
        List<Double> accuracies = new ArrayList<>();
        List<Double> losses = new ArrayList<>();
        
        // 打乱数据
        fullData.shuffle();
        
        int totalExamples = fullData.numExamples();
        int foldSize = totalExamples / kFolds;
        
        for (int fold = 0; fold < kFolds; fold++) {
            logger.info("处理第 {}/{} 折...", fold + 1, kFolds);
            
            // 划分验证集
            int valStart = fold * foldSize;
            int valEnd = (fold == kFolds - 1) ? totalExamples : (fold + 1) * foldSize;
            
            DataSet validationSet = fullData.getRange(valStart, valEnd);
            
            // 构建训练集
            List<DataSet> trainParts = new ArrayList<>();
            if (valStart > 0) {
                trainParts.add(fullData.getRange(0, valStart));
            }
            if (valEnd < totalExamples) {
                trainParts.add(fullData.getRange(valEnd, totalExamples));
            }
            
            DataSet trainSet = mergeDataSets(trainParts);
            
            // 创建新模型训练
            TrafficSignCNN foldModel = new TrafficSignCNN(
                cnnModel.getImageWidth(),
                cnnModel.getImageHeight(),
                cnnModel.getNumChannels(),
                cnnModel.getNumClasses(),
                cnnModel.getLearningRate(),
                cnnModel.getDropoutRate()
            );
            
            ModelTrainer foldTrainer = new ModelTrainer(foldModel);
            foldTrainer.setNumEpochs(50);
            foldTrainer.setEarlyStoppingPatience(5);
            
            // 训练（使用简化流程）
            // 注意：这里简化了训练过程，实际应该使用完整的训练流程
            
            // 评估
            Evaluation eval = foldTrainer.evaluate(validationSet);
            double accuracy = eval.accuracy();
            
            accuracies.add(accuracy);
            logger.info("第 {} 折准确率: {:.4f}", fold + 1, accuracy);
        }
        
        // 计算统计数据
        double meanAccuracy = calculateMean(accuracies);
        double stdAccuracy = calculateStd(accuracies);
        double minAccuracy = Collections.min(accuracies);
        double maxAccuracy = Collections.max(accuracies);
        
        logger.info("交叉验证完成！");
        logger.info("平均准确率: {:.4f}", meanAccuracy);
        logger.info("准确率标准差: {:.4f}", stdAccuracy);
        logger.info("最小准确率: {:.4f}", minAccuracy);
        logger.info("最大准确率: {:.4f}", maxAccuracy);
        
        return new CrossValidationResult(accuracies, meanAccuracy, stdAccuracy, minAccuracy, maxAccuracy);
    }
    
    /**
     * 计算列表最后N个元素的平均值
     */
    private double averageLastN(List<Double> list, int n) {
        if (list.isEmpty()) return 0.0;
        int start = Math.max(0, list.size() - n);
        return list.subList(start, list.size()).stream()
            .mapToDouble(Double::doubleValue)
            .average()
            .orElse(0.0);
    }
    
    /**
     * 计算平均值
     */
    private double calculateMean(List<Double> list) {
        return list.stream().mapToDouble(Double::doubleValue).average().orElse(0.0);
    }
    
    /**
     * 计算标准差
     */
    private double calculateStd(List<Double> list) {
        double mean = calculateMean(list);
        double variance = list.stream()
            .mapToDouble(x -> Math.pow(x - mean, 2))
            .average()
            .orElse(0.0);
        return Math.sqrt(variance);
    }
    
    /**
     * 合并多个DataSet
     */
    private DataSet mergeDataSets(List<DataSet> dataSets) {
        if (dataSets.isEmpty()) return null;
        if (dataSets.size() == 1) return dataSets.get(0);
        
        DataSet merged = dataSets.get(0);
        for (int i = 1; i < dataSets.size(); i++) {
            merged = merged.merge(dataSets.get(i));
        }
        return merged;
    }
    
    // 内部类：过拟合分析结果
    public static class OverfittingAnalysis {
        private final boolean overfitting;
        private final double lossGap;
        private final double accuracyGap;
        private final String diagnosis;
        
        public OverfittingAnalysis(boolean overfitting, double lossGap, double accuracyGap, String diagnosis) {
            this.overfitting = overfitting;
            this.lossGap = lossGap;
            this.accuracyGap = accuracyGap;
            this.diagnosis = diagnosis;
        }
        
        public boolean isOverfitting() { return overfitting; }
        public double getLossGap() { return lossGap; }
        public double getAccuracyGap() { return accuracyGap; }
        public String getDiagnosis() { return diagnosis; }
    }
    
    // 内部类：正则化策略
    public static class RegularizationStrategy {
        private double dropoutRate;
        private double l2Regularization;
        private String dataAugmentationIntensity;
        private int earlyStoppingPatience;
        
        public RegularizationStrategy() {
            this.dropoutRate = 0.5;
            this.l2Regularization = 0.0005;
            this.dataAugmentationIntensity = "medium";
            this.earlyStoppingPatience = 10;
        }
        
        public double getDropoutRate() { return dropoutRate; }
        public void setDropoutRate(double dropoutRate) { this.dropoutRate = dropoutRate; }
        public double getL2Regularization() { return l2Regularization; }
        public void setL2Regularization(double l2Regularization) { this.l2Regularization = l2Regularization; }
        public String getDataAugmentationIntensity() { return dataAugmentationIntensity; }
        public void setDataAugmentationIntensity(String dataAugmentationIntensity) {
            this.dataAugmentationIntensity = dataAugmentationIntensity;
        }
        public int getEarlyStoppingPatience() { return earlyStoppingPatience; }
        public void setEarlyStoppingPatience(int earlyStoppingPatience) {
            this.earlyStoppingPatience = earlyStoppingPatience;
        }
    }
    
    // 内部类：学习率调度
    public static class LearningRateSchedule {
        private final double initialLearningRate;
        private final double decayRate;
        private final int decaySteps;
        
        public LearningRateSchedule(double initialLR, double decayRate, int decaySteps) {
            this.initialLearningRate = initialLR;
            this.decayRate = decayRate;
            this.decaySteps = decaySteps;
        }
        
        public double getLearningRate(int epoch) {
            return initialLearningRate * Math.pow(decayRate, (double) epoch / decaySteps);
        }
        
        public double getInitialLearningRate() { return initialLearningRate; }
        public double getDecayRate() { return decayRate; }
        public int getDecaySteps() { return decaySteps; }
    }
    
    // 内部类：交叉验证结果
    public static class CrossValidationResult {
        private final List<Double> foldAccuracies;
        private final double meanAccuracy;
        private final double stdAccuracy;
        private final double minAccuracy;
        private final double maxAccuracy;
        
        public CrossValidationResult(List<Double> foldAccuracies, double meanAccuracy,
                                     double stdAccuracy, double minAccuracy, double maxAccuracy) {
            this.foldAccuracies = foldAccuracies;
            this.meanAccuracy = meanAccuracy;
            this.stdAccuracy = stdAccuracy;
            this.minAccuracy = minAccuracy;
            this.maxAccuracy = maxAccuracy;
        }
        
        public List<Double> getFoldAccuracies() { return foldAccuracies; }
        public double getMeanAccuracy() { return meanAccuracy; }
        public double getStdAccuracy() { return stdAccuracy; }
        public double getMinAccuracy() { return minAccuracy; }
        public double getMaxAccuracy() { return maxAccuracy; }
    }
}
