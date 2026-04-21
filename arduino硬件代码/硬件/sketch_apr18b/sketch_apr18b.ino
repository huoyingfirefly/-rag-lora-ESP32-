#include <Wire.h>
#include<WiFi.h>
#include <SPI.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <U8g2lib.h>
#include <HTTPClient.h>
U8G2_SSD1306_128X64_NONAME_F_HW_I2C u8g2(U8G2_R0, /* reset=*/ U8X8_PIN_NONE);
const char*ssid ="";WiFi名
const char*pwd ="";WiFi密码
const char* baseUrl  = "xxx.xx/ask/";//必须按照这个格式
char inputBuf[128];
void displayAnswer(String text) {
  u8g2.clearBuffer();
  u8g2.setFont(u8g2_font_unifont_t_gb2312); 

  int maxCharsPerLine = 20;      // 每行最多 8 个汉字（16 像素/字，128/16=8）
  int lineHeight = 16;          // 行高 16 像素
  int y = 12;                   // 起始 Y 坐标（第一行）
  int len = text.length();
  int start = 0;

  while (start < len && y <= 64 - lineHeight) {
    int endPos = start + maxCharsPerLine;
    if (endPos >= len) endPos = len;

    // 防止在汉字中间截断（简单起见，直接按字符数截取）
    String line = text.substring(start, endPos);
    u8g2.setCursor(0, y);
    u8g2.print(line);
    
    y += lineHeight;
    start = endPos;
  }

  u8g2.sendBuffer();
}
int idx=0;
String urlEncode(String str) {
  String encoded = "";
  char c;
  for (int i = 0; i < str.length(); i++) {
    c = str.charAt(i);
    if (isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') {
      encoded += c;
    } else if (c == ' ') {
      encoded += '+';
    } else {
      encoded += '%';
      encoded += String(c, HEX);
    }
  }
  return encoded;
}



#define SCREEN_WIDTH 128
#define SCREEN_HEIGHT 64
Adafruit_SSD1306 display(SCREEN_WIDTH, SCREEN_HEIGHT, &Wire, -1);



uint8_t frameBuffer[1024];
// 定义帧缓存（128x64屏需要1024字节）
void loadFrame(const uint8_t* frameData) {
  memset(frameBuffer, 0, sizeof(frameBuffer));
  memcpy_P(frameBuffer, frameData, sizeof(frameBuffer));
}
void sendToAPI(char *txt) {
  // 显示发送状态
  u8g2.clearBuffer();
  u8g2.setFont(u8g2_font_unifont_t_gb2312);  // 中文支持
  u8g2.setCursor(0, 12);
  u8g2.print("发送: ");
  u8g2.print(txt);
  u8g2.sendBuffer();

  HTTPClient http;
  String encodedQuery = urlEncode(String(txt));
  String url = String(baseUrl) + "?query=" + encodedQuery;

  Serial.println("=== 请求详情 ===");
  Serial.print("原始文本: "); Serial.println(txt);
  Serial.print("编码后: "); Serial.println(encodedQuery);
  Serial.print("完整URL: "); Serial.println(url);

  http.begin(url);
  http.addHeader("Content-Type", "application/x-www-form-urlencoded");
  http.setTimeout(15000);

  int httpCode = http.GET();
  Serial.print("状态码: "); Serial.println(httpCode);

  u8g2.clearBuffer();
  u8g2.setFont(u8g2_font_unifont_t_chinese1);
  u8g2.setCursor(0, 12);
  u8g2.print(txt);
  u8g2.print(":");

  if (httpCode > 0) {
    if (httpCode == 200) {
      String payload = http.getString();
      Serial.print("响应: "); Serial.println(payload);

      // 简单 JSON 解析（建议使用 ArduinoJson 库）
      int start = payload.indexOf("\"answer\":\"");
      if (start != -1) {
        start += 10;
        int end = payload.indexOf("\"", start);
       if (end != -1) {
  String answer = payload.substring(start, end);
  displayAnswer(answer);  // 改用多行显示函数
}
      }
    } else {
      String error = http.getString();
      Serial.print("HTTP错误 "); Serial.print(httpCode); Serial.print(": "); Serial.println(error);
      u8g2.setCursor(0, 28);
      u8g2.print("HTTP错误 ");
      u8g2.print(httpCode);
    }
  } else {
    String error = http.errorToString(httpCode);
    Serial.print("请求失败: "); Serial.println(error);
    u8g2.setCursor(0, 28);
    u8g2.print("请求失败");
  }

  u8g2.sendBuffer();
  http.end();
  delay(3000);
}
void setup() {
  WiFi.begin(ssid,pwd);
  Serial.begin(9600);
  u8g2.begin();
  u8g2.enableUTF8Print();           // 启用 UTF-8 打印支持
  u8g2.setFont(u8g2_font_unifont_t_chinese1); 

}


  


void loop() {
  // 处理串口输入
  if (Serial.available() > 0) {
    char c = Serial.read();
    
    // 回显到串口
    Serial.print(c);
    
    if (c == '\n' || c == '\r') {
      if (idx > 0) {
        inputBuf[idx] = '\0';
        Serial.print("\nsend: ");
        u8g2.setCursor(0, 15);
        Serial.println(inputBuf);
        sendToAPI(inputBuf);
        
        // 重置缓冲区
        memset(inputBuf, 0, sizeof(inputBuf));
        idx = 0;
        
        Serial.println("\n等待输入新问题...");
      }
    } else {
      if (idx < sizeof(inputBuf) - 1) {
        inputBuf[idx++] = c;
      }
    }
  }
  
  // 每10秒检查一次WiFi状态
  static unsigned long lastCheck = 0;
  if (millis() - lastCheck > 10000) {
    lastCheck = millis();
    
    if (WiFi.status() != WL_CONNECTED) {
      Serial.println("WiFi断开，尝试重连...");
      WiFi.reconnect();
    }
  }
  
  delay(10); // 小延迟避免CPU占用过高
}
