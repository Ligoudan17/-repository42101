package com.traffic.preprocessing;

import org.junit.Before;
import org.junit.Test;
import org.nd4j.linalg.api.ndarray.INDArray;

import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import static org.junit.Assert.*;

/**
 * 图像预处理器测试类
 */
public class ImagePreprocessorTest {
    
    private ImagePreprocessor preprocessor;
    private String testDataDir;
    
    @Before
    public void setUp() {
        preprocessor = new ImagePreprocessor(64, 64, true, false);
        testDataDir = "target/test-data";
    }
    
    @Test
    public void testConstructor() {
        assertEquals(64, preprocessor.getTargetWidth());
        assertEquals(64, preprocessor.getTargetHeight());
        assertTrue(preprocessor.isNormalize());
        assertFalse(preprocessor.isGrayscale());
    }
    
    @Test
    public void testConstructorWithDifferentParams() {
        ImagePreprocessor p = new ImagePreprocessor(32, 32, false, true);
        assertEquals(32, p.getTargetWidth());
        assertEquals(32, p.getTargetHeight());
        assertFalse(p.isNormalize());
        assertTrue(p.isGrayscale());
    }
    
    @Test
    public void testIsValidImageWithNonExistentFile() {
        assertFalse(preprocessor.isValidImage("non_existent_file.jpg"));
    }
    
    @Test
    public void testIsValidImageWithInvalidFile() {
        // 创建一个无效的图像文件（空文件）
        try {
            Path testFile = Files.createTempFile("test", ".jpg");
            assertFalse(preprocessor.isValidImage(testFile.toString()));
            Files.delete(testFile);
        } catch (IOException e) {
            // 忽略
        }
    }
    
    @Test
    public void testPreprocessWithInvalidPath() {
        try {
            preprocessor.preprocess("non_existent_file.jpg");
            fail("应该抛出IOException");
        } catch (IOException e) {
            // 预期行为
            assertTrue(e.getMessage().contains("无法读取图像"));
        }
    }
    
    @Test
    public void testPreprocessBatchWithEmptyList() {
        List<String> emptyList = new ArrayList<>();
        List<INDArray> result = preprocessor.preprocessBatch(emptyList);
        assertTrue(result.isEmpty());
    }
    
    @Test
    public void testCleanDatasetWithNonExistentDir() {
        try {
            preprocessor.cleanDataset("non_existent_dir");
            fail("应该抛出IOException");
        } catch (IOException e) {
            // 预期行为
        }
    }
    
    @Test
    public void testImageAugmenterConstructor() {
        ImageAugmenter augmenter = new ImageAugmenter(preprocessor);
        
        // 验证默认参数
        assertEquals(15.0, augmenter.getRotationRange(), 0.001);
        assertEquals(0.1, augmenter.getWidthShiftRange(), 0.001);
        assertEquals(0.1, augmenter.getHeightShiftRange(), 0.001);
        assertEquals(0.1, augmenter.getZoomRange(), 0.001);
        assertEquals(0.2, augmenter.getBrightnessRange(), 0.001);
        assertEquals(0.05, augmenter.getNoiseLevel(), 0.001);
        assertFalse(augmenter.isHorizontalFlip());
        assertFalse(augmenter.isVerticalFlip());
    }
    
    @Test
    public void testImageAugmenterSetters() {
        ImageAugmenter augmenter = new ImageAugmenter(preprocessor);
        
        augmenter.setRotationRange(20.0);
        augmenter.setWidthShiftRange(0.15);
        augmenter.setHeightShiftRange(0.15);
        augmenter.setZoomRange(0.15);
        augmenter.setBrightnessRange(0.25);
        augmenter.setHorizontalFlip(true);
        augmenter.setVerticalFlip(true);
        augmenter.setNoiseLevel(0.08);
        
        assertEquals(20.0, augmenter.getRotationRange(), 0.001);
        assertEquals(0.15, augmenter.getWidthShiftRange(), 0.001);
        assertEquals(0.15, augmenter.getHeightShiftRange(), 0.001);
        assertEquals(0.15, augmenter.getZoomRange(), 0.001);
        assertEquals(0.25, augmenter.getBrightnessRange(), 0.001);
        assertEquals(0.08, augmenter.getNoiseLevel(), 0.001);
        assertTrue(augmenter.isHorizontalFlip());
        assertTrue(augmenter.isVerticalFlip());
    }
    
    @Test
    public void testAugmentWithInvalidPath() {
        ImageAugmenter augmenter = new ImageAugmenter(preprocessor);
        List<INDArray> result = augmenter.augment("non_existent_file.jpg", 3);
        assertTrue(result.isEmpty());
    }
    
    @Test
    public void testAugmentWithZeroCount() {
        ImageAugmenter augmenter = new ImageAugmenter(preprocessor);
        List<INDArray> result = augmenter.augment("test.jpg", 0);
        // 即使文件不存在，也应该返回空列表
        // 实际测试时需要真实图像文件
    }
}
