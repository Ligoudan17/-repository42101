package com.traffic.util;

/**
 * 字符串工具类
 * 提供Java 8兼容的字符串操作方法
 */
public final class StringUtil {
    
    private StringUtil() {
        // 私有构造函数，防止实例化
    }
    
    /**
     * 重复字符串指定次数
     * Java 8兼容版本，替代Java 11的String.repeat()
     * 
     * @param str 要重复的字符串
     * @param count 重复次数
     * @return 重复后的字符串
     */
    public static String repeat(String str, int count) {
        if (count <= 0) {
            return "";
        }
        if (count == 1) {
            return str;
        }
        
        StringBuilder sb = new StringBuilder(str.length() * count);
        for (int i = 0; i < count; i++) {
            sb.append(str);
        }
        return sb.toString();
    }
    
    /**
     * 解析Java版本号
     * 处理不同格式的版本字符串：
     * - Java 8及以下: "1.8.0_301" -> 8
     * - Java 9及以上: "11.0.12" -> 11, "17" -> 17
     * 
     * @param versionString Java版本字符串 (System.getProperty("java.version"))
     * @return 主版本号，解析失败返回-1
     */
    public static int parseJavaVersion(String versionString) {
        if (versionString == null || versionString.isEmpty()) {
            return -1;
        }
        
        try {
            String[] parts = versionString.split("\\.");
            
            if (parts.length == 0) {
                return -1;
            }
            
            // 解析第一个部分
            int firstPart = parseIntSafely(parts[0]);
            
            // 对于 "1.x" 格式 (Java 8及以下), 实际版本是第二部分
            if (firstPart == 1 && parts.length >= 2) {
                return parseIntSafely(parts[1]);
            }
            
            // 对于 "9", "11", "17" 等格式 (Java 9及以上)
            return firstPart;
            
        } catch (Exception e) {
            return -1;
        }
    }
    
    /**
     * 安全解析整数
     * 处理可能包含非数字字符的情况，如 "8_301" 或 "0_301"
     * 
     * @param str 要解析的字符串
     * @return 解析出的整数，失败返回-1
     */
    private static int parseIntSafely(String str) {
        if (str == null || str.isEmpty()) {
            return -1;
        }
        
        // 提取前导数字
        StringBuilder numStr = new StringBuilder();
        for (char c : str.toCharArray()) {
            if (Character.isDigit(c)) {
                numStr.append(c);
            } else {
                break;
            }
        }
        
        if (numStr.length() == 0) {
            return -1;
        }
        
        try {
            return Integer.parseInt(numStr.toString());
        } catch (NumberFormatException e) {
            return -1;
        }
    }
    
    /**
     * 检查Java版本是否满足最低要求
     * 
     * @param versionString Java版本字符串
     * @param requiredMajorVersion 要求的最低主版本
     * @return true如果满足要求
     */
    public static boolean isJavaVersionAtLeast(String versionString, int requiredMajorVersion) {
        int actualVersion = parseJavaVersion(versionString);
        return actualVersion >= requiredMajorVersion;
    }
}
