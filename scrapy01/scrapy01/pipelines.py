class HongloumengPipeline:
    def open_spider(self, spider):
        self.file = open('hongloumeng.txt', 'w', encoding='utf-8')

    def process_item(self, item, spider):
        self.file.write(f"===== {item.get('title', '')} =====\n")
        self.file.write(f"【简介】{item.get('first_content', '')}\n\n")
        self.file.write(f"{item['content']}\n\n")
        return item

    def close_spider(self, spider):
        self.file.close()
