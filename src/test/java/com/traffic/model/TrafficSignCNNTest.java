package com.traffic.model;

import org.junit.Before;
import org.junit.Test;

import static org.junit.Assert.*;

/**
 * CNN模型测试类
 */
public class TrafficSignCNNTest {
    
    private TrafficSignCNN cnnModel;
    private static final int IMAGE_WIDTH = 64;
    private static final int IMAGE_HEIGHT = 64;
    private static final int NUM_CHANNELS = 3;
    private static final int NUM_CLASSES = 43;
    private static final double LEARNING_RATE = 0.001;
    private static final double DROPOUT_RATE = 0.5;
    
    @Before
    public void setUp() {
        cnnModel = new TrafficSignCNN(
            IMAGE_WIDTH, IMAGE_HEIGHT, NUM_CHANNELS,
            NUM_CLASSES, LEARNING_RATE, DROPOUT_RATE);
    }
    
    @Test
    public void testConstructor() {
        assertEquals(IMAGE_WIDTH, cnnModel.getImageWidth());
        assertEquals(IMAGE_HEIGHT, cnnModel.getImageHeight());
        assertEquals(NUM_CHANNELS, cnnModel.getNumChannels());
        assertEquals(NUM_CLASSES, cnnModel.getNumClasses());
        assertEquals(LEARNING_RATE, cnnModel.getLearningRate(), 0.0001);
        assertEquals(DROPOUT_RATE, cnnModel.getDropoutRate(), 0.0001);
    }
    
    @Test
    public void testModelNotNull() {
        assertNotNull(cnnModel.getModel());
        assertNotNull(cnnModel.getConfiguration());
    }
    
    @Test
    public void testModelInitialization() {
        // 验证模型可以初始化
        assertNotNull(cnnModel.getModel().getLayerWiseConfigurations());
    }
    
    @Test
    public void testBuildSimpleModel() {
        // 创建新模型并构建简化版
        TrafficSignCNN simpleModel = new TrafficSignCNN(
            IMAGE_WIDTH, IMAGE_HEIGHT, NUM_CHANNELS,
            NUM_CLASSES, LEARNING_RATE, DROPOUT_RATE);
        
        simpleModel.buildSimpleModel();
        assertNotNull(simpleModel.getModel());
        assertNotNull(simpleModel.getConfiguration());
    }
    
    @Test
    public void testBuildLeNetModel() {
        // 创建新模型并构建LeNet版本
        TrafficSignCNN lenetModel = new TrafficSignCNN(
            IMAGE_WIDTH, IMAGE_HEIGHT, NUM_CHANNELS,
            NUM_CLASSES, LEARNING_RATE, DROPOUT_RATE);
        
        lenetModel.buildLeNetModel();
        assertNotNull(lenetModel.getModel());
        assertNotNull(lenetModel.getConfiguration());
    }
    
    @Test
    public void testDifferentImageSizes() {
        // 测试不同的图像尺寸
        TrafficSignCNN smallModel = new TrafficSignCNN(
            32, 32, 1, 10, 0.01, 0.3);
        
        assertEquals(32, smallModel.getImageWidth());
        assertEquals(32, smallModel.getImageHeight());
        assertEquals(1, smallModel.getNumChannels());
        assertEquals(10, smallModel.getNumClasses());
        assertEquals(0.01, smallModel.getLearningRate(), 0.0001);
        assertEquals(0.3, smallModel.getDropoutRate(), 0.0001);
    }
    
    @Test
    public void testGrayscaleModel() {
        // 测试单通道（灰度图）模型
        TrafficSignCNN grayscaleModel = new TrafficSignCNN(
            64, 64, 1, 43, 0.001, 0.5);
        
        assertEquals(1, grayscaleModel.getNumChannels());
        assertNotNull(grayscaleModel.getModel());
    }
    
    @Test
    public void testDifferentClassCounts() {
        // 测试不同类别数量
        int[] classCounts = {2, 10, 20, 100};
        
        for (int numClasses : classCounts) {
            TrafficSignCNN model = new TrafficSignCNN(
                64, 64, 3, numClasses, 0.001, 0.5);
            assertEquals(numClasses, model.getNumClasses());
            assertNotNull(model.getModel());
        }
    }
    
    @Test
    public void testDifferentLearningRates() {
        // 测试不同学习率
        double[] learningRates = {0.1, 0.01, 0.001, 0.0001, 0.00001};
        
        for (double lr : learningRates) {
            TrafficSignCNN model = new TrafficSignCNN(
                64, 64, 3, 43, lr, 0.5);
            assertEquals(lr, model.getLearningRate(), 0.000001);
            assertNotNull(model.getModel());
        }
    }
    
    @Test
    public void testDifferentDropoutRates() {
        // 测试不同Dropout率
        double[] dropoutRates = {0.0, 0.1, 0.3, 0.5, 0.7};
        
        for (double dr : dropoutRates) {
            TrafficSignCNN model = new TrafficSignCNN(
                64, 64, 3, 43, 0.001, dr);
            assertEquals(dr, model.getDropoutRate(), 0.0001);
            assertNotNull(model.getModel());
        }
    }
    
    @Test
    public void testModelConfiguration() {
        // 验证配置不为空
        assertNotNull(cnnModel.getConfiguration().getConfs());
        assertTrue(cnnModel.getConfiguration().getConfs().size() > 0);
    }
}
