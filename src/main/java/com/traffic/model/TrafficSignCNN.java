package com.traffic.model;

import org.deeplearning4j.nn.api.OptimizationAlgorithm;
import org.deeplearning4j.nn.conf.MultiLayerConfiguration;
import org.deeplearning4j.nn.conf.NeuralNetConfiguration;
import org.deeplearning4j.nn.conf.inputs.InputType;
import org.deeplearning4j.nn.conf.layers.*;
import org.deeplearning4j.nn.multilayer.MultiLayerNetwork;
import org.deeplearning4j.nn.weights.WeightInit;
import org.deeplearning4j.optimize.listeners.ScoreIterationListener;
import org.nd4j.linalg.activations.Activation;
import org.nd4j.linalg.learning.config.Adam;
import org.nd4j.linalg.lossfunctions.LossFunctions;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * 交通标志识别CNN模型
 * 基于卷积神经网络的交通标志分类模型
 */
public class TrafficSignCNN {
    private static final Logger logger = LoggerFactory.getLogger(TrafficSignCNN.class);
    
    // 模型参数
    private final int imageWidth;
    private final int imageHeight;
    private final int numChannels;
    private final int numClasses;
    private final double learningRate;
    private final double dropoutRate;
    
    // 模型
    private MultiLayerNetwork model;
    private MultiLayerConfiguration configuration;
    
    /**
     * 构造函数
     */
    public TrafficSignCNN(int imageWidth, int imageHeight, int numChannels, 
                          int numClasses, double learningRate, double dropoutRate) {
        this.imageWidth = imageWidth;
        this.imageHeight = imageHeight;
        this.numChannels = numChannels;
        this.numClasses = numClasses;
        this.learningRate = learningRate;
        this.dropoutRate = dropoutRate;
        
        buildModel();
    }
    
    /**
     * 构建CNN模型
     */
    private void buildModel() {
        logger.info("构建CNN模型...");
        logger.info("图像尺寸: {}x{}x{}", imageWidth, imageHeight, numChannels);
        logger.info("类别数量: {}", numClasses);
        logger.info("学习率: {}", learningRate);
        logger.info("Dropout率: {}", dropoutRate);
        
        // 构建模型配置
        configuration = new NeuralNetConfiguration.Builder()
            .seed(123)
            .optimizationAlgo(OptimizationAlgorithm.STOCHASTIC_GRADIENT_DESCENT)
            .updater(new Adam(learningRate))
            .l2(0.0005)
            .list()
            
            // 第一组：卷积层 + 激活 + 池化 + Dropout
            // 输入: [batch, channels, height, width] = [?, numChannels, imageHeight, imageWidth]
            .layer(0, new ConvolutionLayer.Builder(5, 5)
                .nIn(numChannels)
                .nOut(32)
                .stride(1, 1)
                .padding(2, 2)
                .activation(Activation.RELU)
                .weightInit(WeightInit.XAVIER)
                .build())
            .layer(1, new SubsamplingLayer.Builder(SubsamplingLayer.PoolingType.MAX)
                .kernelSize(2, 2)
                .stride(2, 2)
                .build())
            .layer(2, new DropoutLayer.Builder(dropoutRate)
                .build())
            
            // 第二组：卷积层 + 激活 + 池化 + Dropout
            .layer(3, new ConvolutionLayer.Builder(5, 5)
                .nOut(64)
                .stride(1, 1)
                .padding(2, 2)
                .activation(Activation.RELU)
                .weightInit(WeightInit.XAVIER)
                .build())
            .layer(4, new SubsamplingLayer.Builder(SubsamplingLayer.PoolingType.MAX)
                .kernelSize(2, 2)
                .stride(2, 2)
                .build())
            .layer(5, new DropoutLayer.Builder(dropoutRate)
                .build())
            
            // 第三组：卷积层 + 激活 + 池化 + Dropout
            .layer(6, new ConvolutionLayer.Builder(3, 3)
                .nOut(128)
                .stride(1, 1)
                .padding(1, 1)
                .activation(Activation.RELU)
                .weightInit(WeightInit.XAVIER)
                .build())
            .layer(7, new SubsamplingLayer.Builder(SubsamplingLayer.PoolingType.MAX)
                .kernelSize(2, 2)
                .stride(2, 2)
                .build())
            .layer(8, new DropoutLayer.Builder(dropoutRate)
                .build())
            
            // 第四组：卷积层 + 激活 + 池化 + Dropout
            .layer(9, new ConvolutionLayer.Builder(3, 3)
                .nOut(256)
                .stride(1, 1)
                .padding(1, 1)
                .activation(Activation.RELU)
                .weightInit(WeightInit.XAVIER)
                .build())
            .layer(10, new SubsamplingLayer.Builder(SubsamplingLayer.PoolingType.MAX)
                .kernelSize(2, 2)
                .stride(2, 2)
                .build())
            .layer(11, new DropoutLayer.Builder(dropoutRate)
                .build())
            
            // 全连接层
            .layer(12, new DenseLayer.Builder()
                .nOut(512)
                .activation(Activation.RELU)
                .weightInit(WeightInit.XAVIER)
                .build())
            .layer(13, new DropoutLayer.Builder(dropoutRate)
                .build())
            
            .layer(14, new DenseLayer.Builder()
                .nOut(256)
                .activation(Activation.RELU)
                .weightInit(WeightInit.XAVIER)
                .build())
            .layer(15, new DropoutLayer.Builder(dropoutRate)
                .build())
            
            // 输出层
            .layer(16, new OutputLayer.Builder(LossFunctions.LossFunction.NEGATIVELOGLIKELIHOOD)
                .nOut(numClasses)
                .activation(Activation.SOFTMAX)
                .weightInit(WeightInit.XAVIER)
                .build())
            
            // 设置输入类型
            .setInputType(InputType.convolutionalFlat(imageHeight, imageWidth, numChannels))
            
            .build();
        
        // 创建模型
        model = new MultiLayerNetwork(configuration);
        model.init();
        
        // 添加监听器，每100次迭代打印一次分数
        model.setListeners(new ScoreIterationListener(100));
        
        logger.info("CNN模型构建完成");
    }
    
    /**
     * 构建简化版模型（适合小数据集）
     */
    public void buildSimpleModel() {
        logger.info("构建简化版CNN模型...");
        
        configuration = new NeuralNetConfiguration.Builder()
            .seed(123)
            .optimizationAlgo(OptimizationAlgorithm.STOCHASTIC_GRADIENT_DESCENT)
            .updater(new Adam(learningRate))
            .l2(0.0005)
            .list()
            
            // 第一组：卷积层 + 激活 + 池化
            .layer(0, new ConvolutionLayer.Builder(3, 3)
                .nIn(numChannels)
                .nOut(16)
                .stride(1, 1)
                .padding(1, 1)
                .activation(Activation.RELU)
                .weightInit(WeightInit.XAVIER)
                .build())
            .layer(1, new SubsamplingLayer.Builder(SubsamplingLayer.PoolingType.MAX)
                .kernelSize(2, 2)
                .stride(2, 2)
                .build())
            
            // 第二组：卷积层 + 激活 + 池化
            .layer(2, new ConvolutionLayer.Builder(3, 3)
                .nOut(32)
                .stride(1, 1)
                .padding(1, 1)
                .activation(Activation.RELU)
                .weightInit(WeightInit.XAVIER)
                .build())
            .layer(3, new SubsamplingLayer.Builder(SubsamplingLayer.PoolingType.MAX)
                .kernelSize(2, 2)
                .stride(2, 2)
                .build())
            
            // 第三组：卷积层 + 激活 + 池化
            .layer(4, new ConvolutionLayer.Builder(3, 3)
                .nOut(64)
                .stride(1, 1)
                .padding(1, 1)
                .activation(Activation.RELU)
                .weightInit(WeightInit.XAVIER)
                .build())
            .layer(5, new SubsamplingLayer.Builder(SubsamplingLayer.PoolingType.MAX)
                .kernelSize(2, 2)
                .stride(2, 2)
                .build())
            .layer(6, new DropoutLayer.Builder(dropoutRate)
                .build())
            
            // 全连接层
            .layer(7, new DenseLayer.Builder()
                .nOut(128)
                .activation(Activation.RELU)
                .weightInit(WeightInit.XAVIER)
                .build())
            .layer(8, new DropoutLayer.Builder(dropoutRate)
                .build())
            
            // 输出层
            .layer(9, new OutputLayer.Builder(LossFunctions.LossFunction.NEGATIVELOGLIKELIHOOD)
                .nOut(numClasses)
                .activation(Activation.SOFTMAX)
                .weightInit(WeightInit.XAVIER)
                .build())
            
            .setInputType(InputType.convolutionalFlat(imageHeight, imageWidth, numChannels))
            .build();
        
        model = new MultiLayerNetwork(configuration);
        model.init();
        model.setListeners(new ScoreIterationListener(100));
        
        logger.info("简化版CNN模型构建完成");
    }
    
    /**
     * 构建LeNet-5风格模型
     */
    public void buildLeNetModel() {
        logger.info("构建LeNet-5风格CNN模型...");
        
        configuration = new NeuralNetConfiguration.Builder()
            .seed(123)
            .optimizationAlgo(OptimizationAlgorithm.STOCHASTIC_GRADIENT_DESCENT)
            .updater(new Adam(learningRate))
            .l2(0.0005)
            .list()
            
            // C1: 卷积层 - 6个5x5卷积核
            .layer(0, new ConvolutionLayer.Builder(5, 5)
                .nIn(numChannels)
                .nOut(6)
                .stride(1, 1)
                .activation(Activation.RELU)
                .weightInit(WeightInit.XAVIER)
                .build())
            
            // S2: 池化层 - 平均池化
            .layer(1, new SubsamplingLayer.Builder(SubsamplingLayer.PoolingType.AVG)
                .kernelSize(2, 2)
                .stride(2, 2)
                .build())
            
            // C3: 卷积层 - 16个5x5卷积核
            .layer(2, new ConvolutionLayer.Builder(5, 5)
                .nOut(16)
                .stride(1, 1)
                .activation(Activation.RELU)
                .weightInit(WeightInit.XAVIER)
                .build())
            
            // S4: 池化层 - 平均池化
            .layer(3, new SubsamplingLayer.Builder(SubsamplingLayer.PoolingType.AVG)
                .kernelSize(2, 2)
                .stride(2, 2)
                .build())
            .layer(4, new DropoutLayer.Builder(dropoutRate)
                .build())
            
            // C5: 卷积层（全连接）
            .layer(5, new DenseLayer.Builder()
                .nOut(120)
                .activation(Activation.RELU)
                .weightInit(WeightInit.XAVIER)
                .build())
            
            // F6: 全连接层
            .layer(6, new DenseLayer.Builder()
                .nOut(84)
                .activation(Activation.RELU)
                .weightInit(WeightInit.XAVIER)
                .build())
            .layer(7, new DropoutLayer.Builder(dropoutRate)
                .build())
            
            // 输出层
            .layer(8, new OutputLayer.Builder(LossFunctions.LossFunction.NEGATIVELOGLIKELIHOOD)
                .nOut(numClasses)
                .activation(Activation.SOFTMAX)
                .weightInit(WeightInit.XAVIER)
                .build())
            
            .setInputType(InputType.convolutionalFlat(imageHeight, imageWidth, numChannels))
            .build();
        
        model = new MultiLayerNetwork(configuration);
        model.init();
        model.setListeners(new ScoreIterationListener(100));
        
        logger.info("LeNet-5风格CNN模型构建完成");
    }
    
    // Getters
    public MultiLayerNetwork getModel() { return model; }
    public MultiLayerConfiguration getConfiguration() { return configuration; }
    public int getImageWidth() { return imageWidth; }
    public int getImageHeight() { return imageHeight; }
    public int getNumChannels() { return numChannels; }
    public int getNumClasses() { return numClasses; }
    public double getLearningRate() { return learningRate; }
    public double getDropoutRate() { return dropoutRate; }
}
