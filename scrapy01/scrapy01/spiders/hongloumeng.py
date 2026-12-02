import re

import scrapy
from scrapy.linkextractors import LinkExtractor
from scrapy.spiders import CrawlSpider, Rule


# 原来这里没有 Item 类，parse_item 里却调用了 hongloumengItem()，会 NameError。
# Item 只负责声明字段，写文件的逻辑已经放在 pipelines.HongloumengPipeline。
class HongloumengItem(scrapy.Item):
    title = scrapy.Field()
    first_content = scrapy.Field()
    content = scrapy.Field()


class HongloumengSpider(CrawlSpider):
    name = "hongloumeng"
    allowed_domains = ["hongloumeng.5000yan.com"]
    # 原来写成 "hongloumeng.5000yan.com/hlm1127.html"，缺少协议头，会报 Missing scheme
    start_urls = ["https://hongloumeng.5000yan.com/hlm1127.html"]

    rules = (
        Rule(
            LinkExtractor(
                # 原来是 next_xpath=... 且末尾带 /@href：
                # 1) LinkExtractor 没有 next_xpath 参数
                # 2) restrict_xpaths 要选元素，不能选属性，否则提取不到任何链接
                restrict_xpaths='//div[@class="chapter-nav-wrapper"]/a[contains(text(), "下一章")]'
            ),
            callback="parse_item",
            follow=True,
        ),
    )

    def parse_item(self, response):
        title = response.xpath(
            "//h1[contains(@class,'title-expand-text')]/text()"
        ).get(default="").strip()
        title = " ".join(title.split())
        title = re.sub(r"^(第[一二三四五六七八九十百零〇]+回)\s*", r"\1 ", title)

        first_content = response.xpath(
            "//div[@class='article-description']/text()"
        ).get(default="").strip()

        # 原来是 /p/text()，<p> 内部的 span、a 标签里的文字会被丢掉，
        # 改成 //text() 取全部文本节点再拼接
        content = "".join(
            response.xpath(
                "//article[contains(@class,'reading-content')]/p//text()"
            ).getall()
        ).strip()

        # 原来是 yield save_content(...)，把 scrapy.Item 当成函数调用，必然 TypeError
        item = HongloumengItem()
        item["title"] = title
        item["first_content"] = first_content
        item["content"] = content
        yield item

    # CrawlSpider 只按 rules 跟进链接，默认不解析 start_urls 这一页本身，
    # 不补这个方法，第一回会被整章漏掉
    def parse_start_url(self, response):
        yield from self.parse_item(response)
